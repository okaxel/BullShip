from functools import lru_cache
from gc import collect as gc_collect
from os import cpu_count, environ, makedirs
from os.path import exists, join as path_join
from threading import Lock as ThreadingSafeLock
from typing import Dict, List, Optional

from langchain_community.chat_models import ChatLlamaCpp
from langchain_community.chat_models.fake import FakeListChatModel
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from app.bull_ship.config import config_get, config_set
from app.bull_ship.globals import FOLDER_MODEL_CACHE
from app.bull_ship.llm.local import LOCAL_MODELS_META, get_model_path


_CONTEXT_LENGTH = 2048
_DEFAULT_PROVIDER = 'online'
_DEFAULT_TEMPERATURE = 0.7
_MODEL_KEYS = ['dummy', 'online'] + list(LOCAL_MODELS_META.keys())


class ModelManager:
    """Manages the lifecycle of LLM providers, including local GGUF models and online APIs."""

    _active_provider: str = _DEFAULT_PROVIDER
    _active_local_provider: Optional[str] = None
    _active_local_llm: Optional[ChatLlamaCpp] = None
    _active_online_model: Optional[BaseChatModel] = None
    _active_online_temperature: float = _DEFAULT_TEMPERATURE
    _initialized: bool = False
    _lock = ThreadingSafeLock()


    @classmethod
    def get_active_provider(cls) -> str:
        """Get active provider.

        Returns:
            str: The name of the active provider.
        """

        return cls._active_provider


    @classmethod
    def get_llm(cls, *, provider: Optional[str] = None,
                temperature: float = _DEFAULT_TEMPERATURE) -> BaseChatModel:
        """Get an instance of the requested LLM provider.
        
        Args:
            provider (Optional[str]): The LLM provider to use. Options can be
                                      listed by ModelManager.get_providers().
                                      If None defaults to the active provider.
            temperature (float): The temperature setting for the LLM (only
                                 applicable for online and local providers).
                                 Defaults to 0.7.        
        Returns:
            BaseChatModel: An instance of the requested LLM provider.

        Raises:
            ValueError: If the provider is unknown or not supported.
        """

        if provider is None:
            provider = cls._active_provider
        if provider == "dummy":
            return cls._get_dummy_llm()
        if provider == "online":
            return cls._get_online_llm(temperature)
        if provider in LOCAL_MODELS_META:
            return cls._get_local_llm(provider, temperature)
        raise ValueError(f"Unknown LLM provider: {provider}")


    @classmethod
    @lru_cache(maxsize=1)
    def get_providers(cls) -> List[str]:
        """Get available provider names

        Returns:
            List[str]: List of existing model keys
        
        Notes:
            This pattern is only to guard the private constant.
        """

        return [k for k in _MODEL_KEYS]


    @classmethod
    def get_status(cls) -> Dict[str, dict]:
        """Get the readiness status of all LLM providers.

        Returns:
            Dict[str, dict]: a dictionary indicating the readiness of each LLM provider.
        """

        makedirs(FOLDER_MODEL_CACHE, exist_ok=True)
        status = {
            "dummy": {"ready": True, "type": "instant"},
            "online": {"ready": True, "type": "api"},
        }
        for key, meta in LOCAL_MODELS_META.items():
            file_path = path_join(FOLDER_MODEL_CACHE, meta["filename"])
            status[key] = {
                "ready": exists(file_path),
                "loaded_in_ram": cls._active_local_provider == key,
                "size_mb": meta["size_mb"],
                "type": "local_gguf",
            }
        return status


    @classmethod
    def initialize(cls) -> None:
        """Initializes the ModelManager on application startup.

        Raises:
            RuntimeError: If cannot read configuration.

        """
        if cls._initialized:
            return
        with cls._lock:
            active_provider = config_get('llm', 'active_provider')
            if active_provider is None:
                raise RuntimeError('Failed to read configuration.')
            cls._set_active_provider(active_provider)


    @classmethod
    def set_active_provider(cls, new_provider: str) -> None:
        """Sets active LLM provider.

        Args:
            new_provider (str): The name of the nev provider to select as active.

        Raises:
            ValueError: If the provider is unknown or not supported.
        """

        with cls._lock:
            cls._set_active_provider(new_provider)


    @classmethod
    def _get_dummy_llm(cls) -> BaseChatModel:
        """Get an instance of the dummy LLM provider.
        
        Returns:
            BaseChatModel: An instance of the dummy LLM provider.
        """

        return FakeListChatModel(responses=["Dummy model response placeholder."])


    @classmethod
    def _get_local_llm(cls, provider_key: str, temperature: float) -> ChatLlamaCpp:
        """Get an instance of a local GGUF LLM provider.
        
        Args:
            provider_key (str): The key of the local GGUF model to load.
            temperature (float): The temperature setting for the LLM.
        
        Returns:
            ChatLlamaCpp: An instance of the requested local GGUF LLM provider.
        """

        with cls._lock:
            # Return already-loaded instance if it matches the requested model
            if cls._active_local_provider == provider_key and cls._active_local_llm is not None:
                cls._active_local_llm.temperature = temperature
                return cls._active_local_llm
            # Free RAM from any previously loaded GGUF model before loading a new one
            if cls._active_local_llm is not None:
                del cls._active_local_llm
                cls._active_local_llm = None
                cls._active_local_provider = None
                gc_collect()
            meta = LOCAL_MODELS_META[provider_key]
            makedirs(FOLDER_MODEL_CACHE, exist_ok=True)
            # Downloads only if missing from mounted volume; thread-safe via _lock
            model_path = get_model_path(provider_key)
            cls._active_local_llm = ChatLlamaCpp(
                model_path=model_path,
                chat_format=meta["chat_format"],
                n_ctx=_CONTEXT_LENGTH,
                n_threads=max(1, (cpu_count() or 2) - 1),
                temperature=temperature,
                verbose=False,
            )
            cls._active_local_provider = provider_key
            return cls._active_local_llm


    @classmethod
    def _get_online_llm(cls, temperature: float) -> BaseChatModel:
        """Get an instance of the online LLM provider (e.g., OpenAI API).
        
        Args:
            temperature (float): The temperature setting for the LLM.

        Returns:
            BaseChatModel: An instance of the online LLM provider.
        """

        if cls._active_online_model is None\
           or cls._active_online_temperature != temperature:
            cls._active_online_model = ChatOpenAI(base_url=environ.get('ONLINE_API_BASE',
                                                                       "https://gen.pollinations.ai"),
                                                  api_key=environ.get('ONLINE_API_KEY',
                                                                      "not-needed"),
                                                  model=environ.get('ONLINE_MODEL_NAME',
                                                                    "openai"),
                                                  temperature=temperature,
                                                  max_retries=1,
                                                  timeout=15)
            cls._active_online_temperature = temperature
        # Fallback to dummy if the free public endpoint rate-limits during a demo
        return cls._active_online_model.with_fallbacks([cls._get_dummy_llm()])


    @classmethod
    def _set_active_provider(cls, new_provider: str) -> None:
        """Sets active LLM provider.

        Args:
            new_provider (str): The name of the nev provider to select as active.

        Raises:
            ValueError: If the provider is unknown or not supported.
        
        Notes:
            Wrapper public function is used to enable calling lock during
            initialization as well.
        """

        if new_provider not in _MODEL_KEYS:
            raise ValueError(f"Unknown LLM provider: {new_provider}")
        cls._active_provider = new_provider
        config_set('llm', 'active_provider', new_provider)
