from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from py_agent.agent import Agent, Options, StaticSubAgentDirectory, StaticToolCatalog
from py_agent.memory import (
    DummyEmbedder,
    InMemoryStore,
    MemoryBank,
    SessionMemory,
    SharedSession,
)
from py_agent.types import Tool

DEFAULT_COORDINATOR_PROMPT = (
    "You are the primary coordinator for an AI agent team. Provide concise, accurate answers "
    "and explain when you call tools or delegate work to specialist sub-agents."
)

ModelProvider = Callable[[], Any]
MemoryProvider = Callable[[], "MemoryBundle"]
ToolProvider = Callable[[], "ToolBundle"]
SubAgentProvider = Callable[[], "SubAgentBundle"]
SharedSessionFactory = Callable[..., SharedSession]
AgentOption = Callable[[Options], None]
Option = Callable[["AgentDevelopmentKit"], None]


class Module(Protocol):
    def name(self) -> str: ...

    def provision(self, kit: "AgentDevelopmentKit") -> None: ...


@dataclass
class MemoryBundle:
    session: SessionMemory
    shared: SharedSessionFactory | None = None


@dataclass
class ToolBundle:
    catalog: StaticToolCatalog | None = None
    tools: list[Tool] = field(default_factory=list)


@dataclass
class SubAgentBundle:
    directory: StaticSubAgentDirectory | None = None
    subagents: list[Any] = field(default_factory=list)


class AgentDevelopmentKit:
    def __init__(self, *opts: Option):
        self.modules: list[Module] = []
        self.bootstrapped = False
        self.model_provider: ModelProvider | None = None
        self.memory_provider: MemoryProvider | None = None
        self.memory_instance: SessionMemory | None = None
        self.shared_factory: SharedSessionFactory | None = None
        self.tool_providers: list[ToolProvider] = []
        self.subagent_providers: list[SubAgentProvider] = []
        self.default_system_prompt = DEFAULT_COORDINATOR_PROMPT
        self.default_context_limit = 8
        self.agent_options: list[AgentOption] = []
        self.utcp = None
        self.code_mode = None
        self.chain_mode = None

        for opt in opts:
            if opt is not None:
                opt(self)
        self.bootstrap()

    @classmethod
    def new(cls, *opts: Option) -> "AgentDevelopmentKit":
        return cls(*opts)

    def bootstrap(self) -> None:
        if self.bootstrapped:
            return
        for module in list(self.modules):
            try:
                module.provision(self)
            except Exception as exc:
                name = module.name() if hasattr(module, "name") else "<unnamed module>"
                raise RuntimeError(f"kit module {name}: {exc}") from exc
        self.bootstrapped = True

    def register_module(self, module: Module) -> None:
        if module is None:
            raise ValueError("kit module cannot be nil")
        self.modules.append(module)
        self.bootstrapped = False

    def use_model_provider(self, provider: ModelProvider) -> None:
        self.model_provider = provider

    def use_memory_provider(self, provider: MemoryProvider) -> None:
        self.memory_provider = provider

    def use_tool_provider(self, provider: ToolProvider | None) -> None:
        if provider is not None:
            self.tool_providers.append(provider)

    def use_subagent_provider(self, provider: SubAgentProvider | None) -> None:
        if provider is not None:
            self.subagent_providers.append(provider)

    def use_agent_option(self, option: AgentOption | None) -> None:
        if option is not None:
            self.agent_options.append(option)

    def set_default_system_prompt(self, prompt: str) -> None:
        self.default_system_prompt = prompt.strip() or DEFAULT_COORDINATOR_PROMPT

    def set_default_context_limit(self, limit: int) -> None:
        self.default_context_limit = limit if limit > 0 else 8

    def build_agent(self, *opts: AgentOption) -> Agent:
        self.bootstrap()
        if self.model_provider is None:
            raise ValueError("kit requires a model provider")
        if self.memory_provider is None:
            raise ValueError("kit requires a memory provider")

        model = self.model_provider()
        memory_bundle = self.memory_provider()
        if memory_bundle.session is None:
            raise ValueError("memory provider: session memory is nil")
        self.memory_instance = self.memory_instance or memory_bundle.session
        self.shared_factory = self.shared_factory or memory_bundle.shared

        tool_bundles = [provider() for provider in self.tool_providers]
        subagent_bundles = [provider() for provider in self.subagent_providers]

        agent_options = Options(
            model=model,
            memory=memory_bundle.session,
            system_prompt=self.default_system_prompt,
            context_limit=self.default_context_limit,
            utcp_client=self.utcp,
            code_mode=self.code_mode,
            code_chain=self.chain_mode,
        )
        for option in [*self.agent_options, *opts]:
            option(agent_options)

        if agent_options.tool_catalog is None:
            agent_options.tool_catalog = next(
                (bundle.catalog for bundle in tool_bundles if bundle.catalog is not None),
                StaticToolCatalog(),
            )
        for bundle in tool_bundles:
            agent_options.tools.extend(tool for tool in bundle.tools if tool is not None)

        if agent_options.subagent_directory is None:
            agent_options.subagent_directory = next(
                (bundle.directory for bundle in subagent_bundles if bundle.directory is not None),
                StaticSubAgentDirectory(),
            )
        for bundle in subagent_bundles:
            agent_options.subagents.extend(
                subagent for subagent in bundle.subagents if subagent is not None
            )

        return Agent(agent_options)

    def new_shared_session(self, local: str, *spaces: str) -> SharedSession:
        self.bootstrap()
        if self.shared_factory is not None:
            return self.shared_factory(local, *spaces)
        if self.memory_instance is None:
            if self.memory_provider is None:
                raise ValueError("kit requires a memory provider")
            bundle = self.memory_provider()
            self.memory_instance = bundle.session
            self.shared_factory = bundle.shared
        return SharedSession(self.memory_instance, local, *spaces)

    def call_tool(self, tool_name: str, args: dict[str, Any]) -> Any:
        return self.utcp.call_tool(tool_name, args)

    def call_tool_stream(self, tool_name: str, args: dict[str, Any]) -> Any:
        return self.utcp.call_tool_stream(tool_name, args)

    def search_tools(self, query: str = "", limit: int = 50) -> Any:
        return self.utcp.search_tools(query, limit)

    Bootstrap = bootstrap
    BuildAgent = build_agent
    NewSharedSession = new_shared_session
    RegisterModule = register_module
    UseModelProvider = use_model_provider
    UseMemoryProvider = use_memory_provider
    UseToolProvider = use_tool_provider
    UseSubAgentProvider = use_subagent_provider
    UseAgentOption = use_agent_option


class ModelModule:
    def __init__(self, module_name: str, provider: ModelProvider):
        self.module_name = module_name or "model"
        self.provider = provider

    def name(self) -> str:
        return self.module_name

    def provision(self, kit: AgentDevelopmentKit) -> None:
        if self.provider is None:
            raise ValueError("model provider is nil")
        kit.use_model_provider(self.provider)


class MemoryModule:
    def __init__(self, module_name: str, provider: MemoryProvider):
        self.module_name = module_name or "memory"
        self.provider = provider

    def name(self) -> str:
        return self.module_name

    def provision(self, kit: AgentDevelopmentKit) -> None:
        if self.provider is None:
            raise ValueError("memory provider is nil")
        kit.use_memory_provider(self.provider)


class ToolModule:
    def __init__(self, module_name: str, provider: ToolProvider):
        self.module_name = module_name or "tools"
        self.provider = provider

    def name(self) -> str:
        return self.module_name

    def provision(self, kit: AgentDevelopmentKit) -> None:
        kit.use_tool_provider(self.provider)


class SubAgentModule:
    def __init__(self, module_name: str, provider: SubAgentProvider):
        self.module_name = module_name or "subagents"
        self.provider = provider

    def name(self) -> str:
        return self.module_name

    def provision(self, kit: AgentDevelopmentKit) -> None:
        kit.use_subagent_provider(self.provider)


def with_module(module: Module) -> Option:
    def apply(kit: AgentDevelopmentKit) -> None:
        kit.register_module(module)

    return apply


def with_modules(*modules: Module) -> Option:
    def apply(kit: AgentDevelopmentKit) -> None:
        for module in modules:
            kit.register_module(module)

    return apply


def with_default_system_prompt(prompt: str) -> Option:
    return lambda kit: kit.set_default_system_prompt(prompt)


def with_default_context_limit(limit: int) -> Option:
    return lambda kit: kit.set_default_context_limit(limit)


def with_agent_options(*opts: AgentOption) -> Option:
    def apply(kit: AgentDevelopmentKit) -> None:
        for opt in opts:
            kit.use_agent_option(opt)

    return apply


def with_subagents(*subagents: Any) -> Option:
    def provider() -> SubAgentBundle:
        return SubAgentBundle(subagents=[subagent for subagent in subagents if subagent is not None])

    return lambda kit: kit.use_subagent_provider(provider)


def with_utcp(client: Any) -> Option:
    return lambda kit: setattr(kit, "utcp", client)


def with_code_mode_utcp(client: Any, model: Any) -> Option:
    def apply(kit: AgentDevelopmentKit) -> None:
        if client is None:
            raise ValueError("codemode UTCP client cannot be nil")
        kit.code_mode = {"client": client, "model": model}

    return apply


def with_chain_mode_utcp(client: Any) -> Option:
    def apply(kit: AgentDevelopmentKit) -> None:
        if client is None:
            raise ValueError("chain UTCP client cannot be nil")
        kit.chain_mode = {"client": client}

    return apply


def model_module(name: str, provider: ModelProvider) -> ModelModule:
    return ModelModule(name, provider)


def memory_module(name: str, provider: MemoryProvider) -> MemoryModule:
    return MemoryModule(name, provider)


def tool_module(name: str, provider: ToolProvider) -> ToolModule:
    return ToolModule(name, provider)


def subagent_module(name: str, provider: SubAgentProvider) -> SubAgentModule:
    return SubAgentModule(name, provider)


def static_model_provider(model: Any) -> ModelProvider:
    return lambda: model


def static_memory_provider(memory: SessionMemory) -> MemoryProvider:
    def provider() -> MemoryBundle:
        return MemoryBundle(session=memory, shared=lambda local, *spaces: SharedSession(memory, local, *spaces))

    return provider


def static_tool_provider(
    tools: list[Tool] | None = None, catalog: StaticToolCatalog | None = None
) -> ToolProvider:
    return lambda: ToolBundle(catalog=catalog, tools=[tool for tool in (tools or []) if tool is not None])


def static_subagent_provider(
    subagents: list[Any] | None = None, directory: StaticSubAgentDirectory | None = None
) -> SubAgentProvider:
    return lambda: SubAgentBundle(
        directory=directory,
        subagents=[subagent for subagent in (subagents or []) if subagent is not None],
    )


def in_memory_memory_module(
    window: int = 8, embedder: Any | None = None, opts: dict[str, Any] | None = None
) -> MemoryModule:
    del opts
    memory = SessionMemory(MemoryBank(InMemoryStore()), short_term_size=window)
    memory.with_embedder(embedder or DummyEmbedder())
    return MemoryModule("memory", static_memory_provider(memory))


New = AgentDevelopmentKit.new
WithModule = with_module
WithModules = with_modules
WithDefaultSystemPrompt = with_default_system_prompt
WithDefaultContextLimit = with_default_context_limit
WithAgentOptions = with_agent_options
WithSubAgents = with_subagents
WithUTCP = with_utcp
WithCodeModeUtcp = with_code_mode_utcp
WithChainModeUtcp = with_chain_mode_utcp
NewModelModule = model_module
NewMemoryModule = memory_module
NewToolModule = tool_module
NewSubAgentModule = subagent_module
StaticModelProvider = static_model_provider
StaticMemoryProvider = static_memory_provider
StaticToolProvider = static_tool_provider
StaticSubAgentProvider = static_subagent_provider
InMemoryMemoryModule = in_memory_memory_module
