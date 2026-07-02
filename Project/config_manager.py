"""
Dynamic configuration management for the trading system.
Handles loading, saving, and updating strategy configuration.
"""

import json
import os
from typing import Dict, Any
import logging

# Default configuration
DEFAULT_STRATEGY_CONFIG = {
    "rsi": {
        "enabled": True,
        "call_threshold": 50,
        "put_threshold": 50
    },
    "ema": {
        "enabled": True,
        "short": 20,
        "long": 50
    },
    "volume": {
        "enabled": True,
        "min_volume": 100000
    },
    "trend": {
        "enabled": True
    },
    "iv_filter": {
        "enabled": True,
        "min_iv": 50
    },
    "gap_filter": {
        "enabled": True,
        "lookback_days": 1
    },
    "fifty_two_week_filter": {
        "enabled": True,
        "threshold_pct": 2
    },
    "pcr": {
        "enabled": True,
        "min_call_pcr": 0.8,
        "max_put_pcr": 1.2
    }
}

CONFIG_FILE = "strategy_config.json"


class ConfigManager:
    _instance = None
    _config = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ConfigManager, cls).__new__(cls)
        return cls._instance
    
    def __init__(self):
        if self._config is None:
            self._config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from JSON file or create default."""
        try:
            if os.path.exists(CONFIG_FILE):
                with open(CONFIG_FILE, 'r') as f:
                    config = json.load(f)
                    logging.info(f"Loaded config from {CONFIG_FILE}")
                    return self._validate_config(config)
            else:
                logging.info(f"Config file not found, creating default config")
                self._save_config(DEFAULT_STRATEGY_CONFIG)
                return DEFAULT_STRATEGY_CONFIG.copy()
        except Exception as e:
            logging.error(f"Error loading config: {e}, using default")
            return DEFAULT_STRATEGY_CONFIG.copy()
    
    def _save_config(self, config: Dict[str, Any]) -> bool:
        """Save configuration to JSON file."""
        try:
            with open(CONFIG_FILE, 'w') as f:
                json.dump(config, f, indent=2)
            logging.info(f"Config saved to {CONFIG_FILE}")
            return True
        except Exception as e:
            logging.error(f"Error saving config: {e}")
            return False
    
    def get_config(self) -> Dict[str, Any]:
        """Get current configuration."""
        return self._config.copy()
    
    def update_config(self, new_config: Dict[str, Any]) -> bool:
        """Update configuration and save to file."""
        try:
            # Validate config structure
            validated_config = self._validate_config(new_config)
            self._config = validated_config
            return self._save_config(self._config)
        except Exception as e:
            logging.error(f"Error updating config: {e}")
            return False
    
    def _validate_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Validate and merge with defaults."""
        validated = DEFAULT_STRATEGY_CONFIG.copy()
        
        # Update RSI config
        if "rsi" in config:
            rsi_config = config["rsi"]
            if isinstance(rsi_config, dict):
                validated["rsi"].update({
                    "enabled": bool(rsi_config.get("enabled", True)),
                    "call_threshold": float(rsi_config.get("call_threshold", 50)),
                    "put_threshold": float(rsi_config.get("put_threshold", 50))
                })
        
        # Update EMA config
        if "ema" in config:
            ema_config = config["ema"]
            if isinstance(ema_config, dict):
                validated["ema"].update({
                    "enabled": bool(ema_config.get("enabled", True)),
                    "short": int(ema_config.get("short", 20)),
                    "long": int(ema_config.get("long", 50))
                })
        
        # Update Volume config
        if "volume" in config:
            volume_config = config["volume"]
            if isinstance(volume_config, dict):
                validated["volume"].update({
                    "enabled": bool(volume_config.get("enabled", True)),
                    "min_volume": int(volume_config.get("min_volume", 100000))
                })
        
        # Update Trend config
        if "trend" in config:
            trend_config = config["trend"]
            if isinstance(trend_config, dict):
                validated["trend"].update({
                    "enabled": bool(trend_config.get("enabled", True))
                })

        # Update IV filter config
        if "iv_filter" in config:
            iv_config = config["iv_filter"]
            if isinstance(iv_config, dict):
                min_iv = float(iv_config.get("min_iv", 50))
                validated["iv_filter"].update({
                    "enabled": bool(iv_config.get("enabled", True)),
                    "min_iv": min_iv
                })

        # Update gap filter config
        if "gap_filter" in config:
            gap_config = config["gap_filter"]
            if isinstance(gap_config, dict):
                lookback_days = int(gap_config.get("lookback_days", 1))
                lookback_days = max(1, min(4, lookback_days))
                validated["gap_filter"].update({
                    "enabled": bool(gap_config.get("enabled", True)),
                    "lookback_days": lookback_days,
                })

        # Update 52-week filter config
        if "fifty_two_week_filter" in config:
            fifty_two_week_config = config["fifty_two_week_filter"]
            if isinstance(fifty_two_week_config, dict):
                threshold_pct = float(fifty_two_week_config.get("threshold_pct", 2))
                threshold_pct = max(0.0, min(20.0, threshold_pct))
                validated["fifty_two_week_filter"].update({
                    "enabled": bool(fifty_two_week_config.get("enabled", True)),
                    "threshold_pct": threshold_pct,
                })
        
        # Update PCR config
        if "pcr" in config:
            pcr_config = config["pcr"]
            if isinstance(pcr_config, dict):
                min_call = float(pcr_config.get("min_call_pcr", 0.8))
                max_put = float(pcr_config.get("max_put_pcr", 1.2))
                validated["pcr"].update({
                    "enabled": bool(pcr_config.get("enabled", True)),
                    "min_call_pcr": min_call,
                    "max_put_pcr": max_put,
                })

        return validated
    
    def get_active_conditions_summary(self) -> str:
        """Get a summary of active conditions for logging."""
        conditions = []
        config = self._validate_config(self._config or {})
        
        if config["rsi"]["enabled"]:
            conditions.append(f"RSI: Enabled ({config['rsi']['call_threshold']}/{config['rsi']['put_threshold']})")
        else:
            conditions.append("RSI: Disabled")
            
        if config["ema"]["enabled"]:
            conditions.append(f"EMA: Enabled ({config['ema']['short']}/{config['ema']['long']})")
        else:
            conditions.append("EMA: Disabled")
            
        if config["volume"]["enabled"]:
            conditions.append(f"Volume: Enabled (min={config['volume']['min_volume']})")
        else:
            conditions.append("Volume: Disabled")
            
        if config["trend"]["enabled"]:
            conditions.append("Trend: Enabled")
        else:
            conditions.append("Trend: Disabled")

        if config["iv_filter"]["enabled"]:
            conditions.append(
                f"IV Filter: Enabled (IV > {config['iv_filter']['min_iv']})"
            )
        else:
            conditions.append("IV Filter: Disabled")

        if config["gap_filter"]["enabled"]:
            conditions.append(f"Gap Continuation: Enabled ({config['gap_filter']['lookback_days']} day(s))")
        else:
            conditions.append("Gap Continuation: Disabled")

        if config["fifty_two_week_filter"]["enabled"]:
            conditions.append(
                f"52W Filter: Enabled (within {config['fifty_two_week_filter']['threshold_pct']}%)"
            )
        else:
            conditions.append("52W Filter: Disabled")

        if config.get("pcr", {}).get("enabled"):
            conditions.append(f"PCR: Enabled (Call>{config['pcr']['min_call_pcr']}, Put<{config['pcr']['max_put_pcr']})")
        else:
            conditions.append("PCR: Disabled")
        
        return " | ".join(conditions)


# Global instance
config_manager = ConfigManager()
