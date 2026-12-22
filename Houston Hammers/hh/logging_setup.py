import logging

from hh.hardening import install_log_protection


def setup_logging(level: int = logging.INFO, settings=None) -> None:
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if settings is None:
        try:
            from hh.config import get_settings

            settings = get_settings()
        except Exception:  # noqa: BLE001
            settings = None
    install_log_protection(settings)
