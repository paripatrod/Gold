"""
Alerting System
===============
Sends alerts when conditions are met (errors, low accuracy, high drawdown, etc.)
"""

import logging
from typing import Dict, List, Optional, Callable
from datetime import datetime, timedelta
from enum import Enum
from dataclasses import dataclass
import requests

logger = logging.getLogger(__name__)


class AlertLevel(Enum):
    """Alert severity levels"""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class AlertRule:
    """Alert rule configuration"""
    name: str
    condition: Callable[[Dict], bool]
    level: AlertLevel
    message_template: str
    cooldown_seconds: int = 300  # Don't alert more than once per cooldown period
    enabled: bool = True


class AlertingSystem:
    """
    Alerting system for monitoring bot health
    
    Features:
    - Multiple alert channels (Discord, Email, etc.)
    - Alert rules with conditions
    - Cooldown periods
    - Alert history
    """
    
    def __init__(self, discord_webhook: Optional[str] = None):
        """
        Initialize alerting system
        
        Args:
            discord_webhook: Discord webhook URL
        """
        self.discord_webhook = discord_webhook
        self.rules: List[AlertRule] = []
        self.alert_history: Dict[str, datetime] = {}
        self.last_alerts: Dict[str, datetime] = {}
    
    def add_rule(self, rule: AlertRule):
        """Add alert rule"""
        self.rules.append(rule)
        logger.info(f"Added alert rule: {rule.name}")
    
    def check_alerts(self, metrics: Dict):
        """
        Check all alert rules against current metrics
        
        Args:
            metrics: Current metrics dictionary
        """
        for rule in self.rules:
            if not rule.enabled:
                continue
            
            # Check cooldown
            last_alert = self.last_alerts.get(rule.name)
            if last_alert:
                if (datetime.now() - last_alert).total_seconds() < rule.cooldown_seconds:
                    continue
            
            # Check condition
            try:
                if rule.condition(metrics):
                    self._trigger_alert(rule, metrics)
                    self.last_alerts[rule.name] = datetime.now()
            except Exception as e:
                logger.error(f"Error checking alert rule {rule.name}: {e}")
    
    def _trigger_alert(self, rule: AlertRule, metrics: Dict):
        """
        Trigger alert
        
        Args:
            rule: Alert rule
            metrics: Current metrics
        """
        try:
            message = rule.message_template.format(**metrics)
            
            # Log alert
            log_level = {
                AlertLevel.INFO: logger.info,
                AlertLevel.WARNING: logger.warning,
                AlertLevel.ERROR: logger.error,
                AlertLevel.CRITICAL: logger.critical
            }[rule.level]
            
            log_level(f"🚨 ALERT [{rule.level.value.upper()}] {rule.name}: {message}")
            
            # Send to Discord if configured
            if self.discord_webhook:
                self._send_discord_alert(rule, message, metrics)
            
            # Record in history
            self.alert_history[rule.name] = datetime.now()
            
        except Exception as e:
            logger.error(f"Error triggering alert {rule.name}: {e}")
    
    def _send_discord_alert(self, rule: AlertRule, message: str, metrics: Dict):
        """Send alert to Discord"""
        if not self.discord_webhook:
            return
        
        try:
            # Color mapping
            colors = {
                AlertLevel.INFO: 0x3498db,      # Blue
                AlertLevel.WARNING: 0xf39c12,   # Orange
                AlertLevel.ERROR: 0xe74c3c,     # Red
                AlertLevel.CRITICAL: 0x8b0000   # Dark Red
            }
            
            embed = {
                "title": f"🚨 {rule.name}",
                "description": message,
                "color": colors.get(rule.level, 0x95a5a6),
                "timestamp": datetime.now().isoformat(),
                "fields": [
                    {"name": "Level", "value": rule.level.value.upper(), "inline": True},
                    {"name": "Time", "value": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "inline": True}
                ]
            }
            
            data = {
                "embeds": [embed]
            }
            
            response = requests.post(self.discord_webhook, json=data, timeout=5)
            if response.status_code != 204:
                logger.warning(f"Discord alert failed: {response.status_code}")
        except Exception as e:
            logger.error(f"Error sending Discord alert: {e}")
    
    def create_default_rules(self):
        """Create default alert rules"""
        # High error rate
        self.add_rule(AlertRule(
            name="High Error Rate",
            condition=lambda m: m.get('error_rate', 0) > 0.1,  # >10% error rate
            level=AlertLevel.ERROR,
            message_template="Error rate is {error_rate:.1%} (threshold: 10%)",
            cooldown_seconds=600
        ))
        
        # Low AI accuracy
        self.add_rule(AlertRule(
            name="Low AI Accuracy",
            condition=lambda m: m.get('ai_accuracy', 1.0) < 0.5,  # <50% accuracy
            level=AlertLevel.WARNING,
            message_template="AI accuracy is {ai_accuracy:.1%} (threshold: 50%)",
            cooldown_seconds=1800
        ))
        
        # High drawdown
        self.add_rule(AlertRule(
            name="High Drawdown",
            condition=lambda m: m.get('drawdown_percent', 0) > 15.0,  # >15% drawdown
            level=AlertLevel.CRITICAL,
            message_template="Drawdown is {drawdown_percent:.1f}% (threshold: 15%)",
            cooldown_seconds=300
        ))
        
        # Connection issues
        self.add_rule(AlertRule(
            name="Connection Issues",
            condition=lambda m: m.get('connection_failures', 0) > 3,
            level=AlertLevel.ERROR,
            message_template="Connection failures: {connection_failures}",
            cooldown_seconds=300
        ))
        
        # Low win rate
        self.add_rule(AlertRule(
            name="Low Win Rate",
            condition=lambda m: m.get('win_rate', 1.0) < 0.4 and m.get('total_trades', 0) >= 10,  # <40% with enough trades
            level=AlertLevel.WARNING,
            message_template="Win rate is {win_rate:.1%} (threshold: 40%)",
            cooldown_seconds=3600
        ))
        
        # High latency
        self.add_rule(AlertRule(
            name="High Latency",
            condition=lambda m: m.get('avg_latency', 0) > 5.0,  # >5 seconds
            level=AlertLevel.WARNING,
            message_template="Average latency is {avg_latency:.2f}s (threshold: 5s)",
            cooldown_seconds=600
        ))


# Global alerting system instance
_alerting_system: Optional[AlertingSystem] = None


def get_alerting_system(discord_webhook: Optional[str] = None) -> AlertingSystem:
    """Get global alerting system instance"""
    global _alerting_system
    if _alerting_system is None:
        _alerting_system = AlertingSystem(discord_webhook)
        _alerting_system.create_default_rules()
    return _alerting_system

