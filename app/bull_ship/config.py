from configparser import ConfigParser
from os import mkdir, sep as os_sep
from os.path import isdir, isfile
from typing import TypeVar

from app.bull_ship.globals import DATA_ROOT


T = TypeVar('T')


_CONFIG_FILE = f"{DATA_ROOT}{os_sep}BullShip.ini"
_DEFAULT_CONFIG = {'llm' : {'active_provider': 'online'}}

_parser = ConfigParser()


def config_get(section: str, option: str, fallback: T = None) -> str | T:
    """Retrieve a configuration option value as a string.

    Args:
        section (str): The configuration section name.
        option (str): The option key within the section.
        fallback (T, optional): Value to return if the section or option is not found.
            Defaults to None.

    Returns:
        str | T: The option value as a string, or the fallback value if missing.
    """
    if not is_loaded():
        load_config()
    return _parser.get(section, option, fallback=fallback)


def config_set(section: str, option: str, value: str | int | float | bool) -> None:
    """Set a configuration option value and persist the configuration to disk.

    Args:
        section (str): The configuration section name. Created if it does not exist.
        option (str): The option key within the section.
        value (str | int | float | bool): The value to store (converted to str).
    """
    if not is_loaded():
        load_config()
    if section.upper() != 'DEFAULT':
        _parser.setdefault(section, {})
    _parser.set(section, option, str(value))
    save_config()


def is_loaded() -> bool:
    """Check whether any configuration sections have been loaded into memory.

    Returns:
        bool: True if at least one section is loaded in the parser, False otherwise.
    """

    return bool(_parser.sections())


def load_config() -> None:
    """Load config.ini into memory, creating it with defaults if missing."""

    if isfile(_CONFIG_FILE):
        _parser.read(_CONFIG_FILE, encoding='utf-8')
    config_changed = False
    for section, section_content in _DEFAULT_CONFIG.items():
        if section not in _parser:
            _parser[section] = section_content
    if config_changed:
        save_config()


def save_config() -> None:
    """Write the in-memory configuration to disk."""

    if not isdir(DATA_ROOT):
        mkdir(DATA_ROOT)
    with open(_CONFIG_FILE, 'w', encoding='utf-8') as out_stream:
        _parser.write(out_stream)