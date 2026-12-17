# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""The factory registers and creates simulation components."""

from __future__ import annotations

import jax

import os
import warnings
from abc import ABC
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from inspect import signature
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar, cast

# TypeVars for type-preserving decorators & methods
RootT = TypeVar("RootT", bound="Factory")
SubT = TypeVar("SubT", bound="Factory")

# ``jax.named_call`` wraps ``create``, so a fixed stack level names a line of
# jax. A warning that skips the frames of jax and of this package names the
# line of the caller: ``warnings.warn(..., skip_file_prefixes=_LIBRARY_FRAMES)``.
_LIBRARY_FRAMES = (
    os.path.dirname(__file__) + os.sep,
    os.path.dirname(jax.__file__) + os.sep,
)


def _normalize_key(key: str) -> str:
    """Normalize a registry key. The function removes spaces, underscores, and
    hyphens, and makes the key lowercase.

    The factory normalizes keys at registration and at lookup, so any spelling
    style (``"CellList"``, ``"cell_list"``, ``"celllist"``) resolves to the
    same registered class. A key that is not a string raises ``TypeError``.
    """
    if not isinstance(key, str):
        raise TypeError(
            f"A registry key must be a string. Got {key!r} of type "
            f"{type(key).__name__}."
        )
    return key.replace(" ", "").replace("_", "").replace("-", "").lower()


def _to_tuples(value: Any) -> Any:
    """Convert nested lists to tuples."""
    return tuple(_to_tuples(v) for v in value) if isinstance(value, list) else value


def _is_tuple_annotation(ann: Any) -> bool:
    """Return whether a parameter annotation expects a tuple (or Optional tuple)."""
    import re
    import types
    import typing
    from typing import get_args, get_origin

    if isinstance(ann, str):
        parts = [p.strip() for p in ann.split("|")]
        for part in parts:
            if part.startswith(("Optional[", "typing.Optional[")) and part.endswith(
                "]"
            ):
                part = part[part.index("[") + 1 : -1].strip()
            if re.match(r"^(?:typing\.)?[Tt]uple(?:\[|$)", part):
                return True
        return False
    origin = get_origin(ann)
    if origin in (typing.Union, types.UnionType):
        return any(_is_tuple_annotation(arg) for arg in get_args(ann))
    return ann is tuple or origin is tuple


@partial(
    jax.tree_util.register_dataclass, drop_fields=["_registry", "__registry_name__"]
)
@dataclass
class Factory(ABC):
    """Base class for components that register and create subclasses by a string key.

    Notes
    ------
    Each concrete subclass gets its own private registry. The factory
    normalizes keys before use: lookup is case-insensitive and ignores spaces,
    underscores, and hyphens (``"CellList"``, ``"cell_list"``, and
    ``"celllist"`` are the same key).

    Example
    --------
    Use Factory as a base class for a specific component type (e.g., `Foo`):

    >>> class Foo(Factory, ABC):
    ...     ...

    Register a concrete subclass of `Foo`:

    >>> @Foo.register("bar")
    ... class Bar(Foo):
    ...     ...

    To create an instance of the subclass:

    >>> component = Foo.create("bar")

    """

    if not TYPE_CHECKING:
        __slots__ = ()

    __registry_name__: ClassVar[str | None]
    _registry: ClassVar[dict[str, type[Factory]]] = {}
    """Dictionary to store the registered subclasses."""

    def __init_subclass__(cls, **kw: Any) -> None:
        super().__init_subclass__(**kw)
        # subclass hook – each concrete root gets its own private registry
        cls._registry = {}
        cls.__registry_name__ = None

        if "create" in cls.__dict__:
            raise TypeError(
                f"{cls.__name__} is not allowed to override the `create` method. "
                "Use `Create` instead for custom instantiation logic."
            )

    @classmethod
    def registry_name(cls) -> str:
        """Return the registry key of this class."""
        name = getattr(cls, "__registry_name__", None)
        if name is None:
            raise KeyError(f"{cls.__name__} is not registered in the Factory.")
        return str(name)

    @property
    def type_name(self) -> str:
        """Return the registry key of the class of this instance."""
        return type(self).registry_name()

    @property
    def metadata(self) -> dict[str, Any]:
        """Serialize the component's dataclass fields for checkpointing and restoration."""
        import dataclasses
        from inspect import signature

        meta: dict[str, Any] = {}

        create_or_ctor = getattr(type(self), "Create", None)
        if create_or_ctor is None:
            create_or_ctor = getattr(type(self), "__init__", None) or type(self)
        try:
            sig = signature(create_or_ctor)
            expected_params = set(sig.parameters.keys())
            expected_params.discard("self")
        except Exception:
            expected_params = set()

        if hasattr(self, "__dataclass_fields__") and len(dataclasses.fields(self)) > 0:
            for f in dataclasses.fields(self):
                if f.name in ("_registry", "__registry_name__") or f.name.startswith(
                    "_"
                ):
                    continue
                is_expected = (
                    not expected_params
                    or f.name in expected_params
                    or f"{f.name}_type" in expected_params
                    or f"{f.name}_kw" in expected_params
                )
                if is_expected:
                    val = getattr(self, f.name)
                    meta[f.name] = self._serialize_value(val)
        else:
            # Fallback to public properties/attributes (excluding callables/methods)
            for k in dir(self):
                if k.startswith("_") or k in (
                    "metadata",
                    "type_name",
                    "registry_name",
                    "Create",
                ):
                    continue
                is_expected = (
                    not expected_params
                    or k in expected_params
                    or f"{k}_type" in expected_params
                    or f"{k}_kw" in expected_params
                )
                if is_expected:
                    try:
                        val = getattr(self, k)
                    except AttributeError:
                        continue
                    if callable(val) and not (expected_params and k in expected_params):
                        continue
                    meta[k] = self._serialize_value(val)
        return meta

    def _serialize_value(self, val: Any) -> Any:
        """Serialize nested components, lists, and arrays."""
        if isinstance(val, Factory):
            return {"type": val.type_name, "kw": val.metadata}
        elif isinstance(val, (list, tuple)):
            return [self._serialize_value(x) for x in val]
        elif isinstance(val, dict):
            return {k: self._serialize_value(v) for k, v in val.items()}
        elif hasattr(val, "ndim"):  # jax/numpy arrays
            if val.ndim == 0:
                item = val.item()
                if isinstance(item, (float, int, bool)):
                    return item
                return float(item)
            return val.tolist()
        elif isinstance(val, (int, float, bool, str, type(None))):
            return val
        elif callable(val):
            from .utils import encode_callable

            try:
                return {"_callable": True, "path": encode_callable(val)}
            except Exception:
                return val
        else:
            if hasattr(val, "metadata") and not callable(val.metadata):
                return val.metadata
            return val

    @staticmethod
    def _is_component_dict(val: Any) -> bool:
        return isinstance(val, dict) and val.keys() == {"type", "kw"}

    @classmethod
    def _deserialize_kws(cls, val: Any) -> Any:
        if isinstance(val, dict):
            if cls._is_component_dict(val):
                return cls._deserialize_component(val)
            if val.keys() == {"_callable", "path"}:
                from .utils import decode_callable

                return decode_callable(val["path"])
            return {k: cls._deserialize_kws(v) for k, v in val.items()}
        elif isinstance(val, list):
            return [cls._deserialize_kws(x) for x in val]
        elif isinstance(val, tuple):
            return tuple(cls._deserialize_kws(x) for x in val)
        return val

    @staticmethod
    def _factory_subclasses() -> list[type[Factory]]:
        """All direct and indirect subclasses of :class:`Factory`, breadth-first."""
        out: list[type[Factory]] = []
        seen: set[type[Factory]] = set()
        queue: list[type[Factory]] = list(Factory.__subclasses__())
        while queue:
            sub = queue.pop(0)
            if sub in seen:
                continue
            seen.add(sub)
            out.append(sub)
            queue.extend(sub.__subclasses__())
        return out

    @classmethod
    def _deserialize_component(cls, data: dict[str, Any]) -> Any:
        type_name = data["type"]
        kw = dict(data.get("kw") or {})
        key = _normalize_key(type_name)
        candidates: tuple[type[Factory], ...] = (
            (cls, *Factory._factory_subclasses())
            if cls is not Factory
            else (*Factory._factory_subclasses(), Factory)
        )
        for root in candidates:
            if key in root._registry:
                return root.create(type_name, **root._deserialize_kws(kw))
        return data

    @classmethod
    def registered_class(cls: type[RootT], key: str) -> type[RootT] | None:
        """Look up a registered subclass by key, or return ``None``."""
        return cast(type[RootT] | None, cls._registry.get(_normalize_key(key)))

    @classmethod
    def accepts_kwarg(cls, key: str, param: str) -> bool:
        """Return whether the registered component's ``Create`` accepts ``param``."""
        sub_cls = cls.registered_class(key)
        create_fn = getattr(sub_cls, "Create", None)
        return create_fn is not None and param in signature(create_fn).parameters

    @classmethod
    @partial(jax.named_call, name="Factory.register")
    def register(
        cls: type[RootT], key: str | None = None
    ) -> Callable[[type[SubT]], type[SubT]]:
        """Register a subclass in the factory's registry.

        This method returns a decorator that registers a class under a
        specific `key`.

        Parameters
        ----------
        key : str or None, optional
            The string key under which to register the subclass. If `None`,
            the method uses the lowercase subclass name as the key.
            The method normalizes keys (lowercase, without spaces,
            underscores, and hyphens), so ``"CellList"``, ``"cell_list"``,
            and ``"celllist"`` all denote the same key.

        Returns
        -------
        Callable[[Type[T]], Type[T]]
            A decorator that registers the class and returns it unchanged.

        Raises
        ------
        ValueError
            If the provided `key` (or the default class name) is already
            registered in the factory's registry for a *different* class, or
            the subclass already declares a different registry name.
            Registering the same class under the same key again (for example
            when you re-run a notebook cell) works and is idempotent.

        Example
        -------
        Register a class named "MyComponent" under the key "mycomp":

        >>> @MyFactory.register("mycomp")
        ... class MyComponent(MyFactory):
        ...     ...

        Register a class named "DefaultComponent" using its own name as the key:

        >>> @MyFactory.register()
        ... class DefaultComponent(MyFactory):
        ...     ...

        """

        def decorator(sub_cls: type[SubT]) -> type[SubT]:
            # Preserve an explicitly provided empty-string key instead of
            # defaulting to the subclass name. Only fall back to the class name
            # when the caller passes `None`.
            k = _normalize_key(sub_cls.__name__ if key is None else key)
            existing_cls = cls._registry.get(k)
            if existing_cls is not None and not (
                existing_cls.__qualname__ == sub_cls.__qualname__
                and existing_cls.__module__ == sub_cls.__module__
            ):
                raise ValueError(
                    f"{cls.__name__}: key '{k}' already registered for {existing_cls.__name__}"
                )
            # Stamp the registered name on the class.
            # Only check for an explicit override on the subclass itself. Base
            # classes may already be registered (e.g., under the empty string
            # key) and should not block subclasses from choosing their own
            # registration name.
            existing = sub_cls.__dict__.get("__registry_name__", None)

            if existing is not None and existing != k:
                raise ValueError(
                    f"{sub_cls.__name__} has __registry_name__={existing!r}, "
                    f"but is being registered as {k!r}."
                )
            cls._registry[k] = sub_cls
            sub_cls.__registry_name__ = k

            return sub_cls

        return decorator

    @staticmethod
    def _resolve_factory_class(ann: Any) -> type[Factory] | None:
        import collections.abc
        import types
        import typing
        from inspect import Parameter
        from typing import get_args, get_origin

        if ann is None or ann is typing.Any or ann is Parameter.empty:
            return None
        if isinstance(ann, str):
            import re

            # Extract the identifiers named by the annotation string
            # ("LinearIntegrator | None" -> {"LinearIntegrator", "None"},
            # "Sequence[ForceModel]" -> {"Sequence", "ForceModel"}) and match
            # type names exactly, so e.g. "Material" does not match
            # "MaterialMatchmaker" by substring.
            names = {
                token.split(".")[-1]
                for token in re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", ann)
            }
            for root in Factory._factory_subclasses():
                if root.__name__ in names:
                    return root
            return None
        origin = get_origin(ann)
        if origin in (typing.Union, types.UnionType):
            for arg in get_args(ann):
                res = Factory._resolve_factory_class(arg)
                if res is not None:
                    return res
            return None
        if origin in (
            list,
            tuple,
            set,
            typing.Sequence,
            collections.abc.Sequence,
            collections.abc.Iterable,
        ):
            args = get_args(ann)
            if args:
                return Factory._resolve_factory_class(args[0])
        if isinstance(ann, type) and issubclass(ann, Factory):
            return ann
        return None

    @classmethod
    @partial(jax.named_call, name="Factory.create")
    def create(cls: type[RootT], key: str, /, **kw: Any) -> RootT:
        """Create and return an instance of a registered subclass.

        This method looks up the subclass registered under the given `key`
        and calls its constructor with the provided arguments. If the subclass
        defines a `Create` method (capitalized), the factory calls that method
        instead of the constructor. This lets subclasses validate or preprocess
        arguments before the factory creates the instance.

        Parameters
        ----------
        key : str
            The registration key of the subclass to create.

        **kw : Any
            Keyword arguments passed to the constructor of the registered subclass.
            Unknown names are warned about and dropped for fixed signatures.

        Returns
        -------
        T
            An instance of the registered subclass.

        Raises
        ------
        KeyError
            If the factory's registry does not contain the provided `key`.
        TypeError
            If `key` is not a string, if required constructor arguments are
            missing, or if the selected constructor rejects an argument.

        Example
        -------
        Given `Foo` factory and `Bar` registered:

        >>> bar_instance = Foo.create("bar", value=42)
        >>> print(bar_instance)
        Bar(value=42)

        """
        if not isinstance(key, str):
            raise TypeError(
                f"{cls.__name__}.create needs the registered name of a "
                f"{cls.__name__} as a string. Got {key!r} of type "
                f"{type(key).__name__}. Available: {list(cls._registry)}"
            )
        try:
            sub_cls = cls._registry[_normalize_key(key)]
        except KeyError as err:
            raise KeyError(
                f"Unknown {cls.__name__} '{key}'. Available: {list(cls._registry)}"
            ) from err

        # Prefer 'Create' if present, else call the class constructor
        create_or_ctor = getattr(sub_cls, "Create", None)
        if create_or_ctor is None:
            create_or_ctor = getattr(sub_cls, "__init__", None) or sub_cls

        # Tell the type checker this callable returns RootT
        factory_callable = cast(
            Callable[..., RootT], getattr(sub_cls, "Create", None) or sub_cls
        )

        sig = signature(create_or_ctor)
        expected_params = list(sig.parameters.keys())
        if "self" in expected_params:
            expected_params.remove("self")
        has_var_keyword = any(
            param.kind == param.VAR_KEYWORD for param in sig.parameters.values()
        )

        # Deserialize keyword arguments contextually based on type annotations
        kw = dict(kw)
        for p, val in list(kw.items()):
            param = sig.parameters.get(p)
            target_cls = None
            if param is not None and param.annotation is not param.empty:
                target_cls = cls._resolve_factory_class(param.annotation)

            if target_cls is not None and cls._is_component_dict(val):
                kw[p] = target_cls._deserialize_component(val)
            elif (
                target_cls is not None
                and isinstance(val, list)
                and all(cls._is_component_dict(x) for x in val)
            ):
                kw[p] = [target_cls._deserialize_component(x) for x in val]
            else:
                kw[p] = cls._deserialize_kws(val)
            # Checkpoint metadata is JSON, which stores sequences as lists.
            # Return the tuples the constructor declares, so that a restored
            # component has the pytree structure of the saved one.
            if (
                param is not None
                and param.annotation is not param.empty
                and _is_tuple_annotation(param.annotation)
            ):
                kw[p] = _to_tuples(kw[p])

        # Unpack nested Factory objects/dicts into _type and _kw arguments if the signature expects them
        for p in list(kw.keys()):
            if p not in expected_params:
                if f"{p}_type" in expected_params or f"{p}_kw" in expected_params:
                    val = kw.pop(p)
                    if isinstance(val, Factory):
                        if f"{p}_type" in expected_params:
                            kw[f"{p}_type"] = val.type_name
                        if f"{p}_kw" in expected_params:
                            kw[f"{p}_kw"] = val.metadata
                    elif isinstance(val, dict) and "type" in val:
                        if f"{p}_type" in expected_params:
                            kw[f"{p}_type"] = val["type"]
                        if f"{p}_kw" in expected_params:
                            kw[f"{p}_kw"] = val.get("kw") or {}

        # If the signature does not accept **kwargs, drop (and warn about) any
        # keyword arguments not expected by the signature. Silently swallowing
        # them would turn a simple typo into a wrong-results-without-error bug.
        if not has_var_keyword:
            dropped = [p for p in kw if p not in expected_params]
            for p in dropped:
                kw.pop(p)
            if dropped:
                warnings.warn(
                    f"{cls.__name__}.create('{key}'): ignoring unknown keyword(s) "
                    f"{dropped}. Expected signature: "
                    f"{sub_cls.__name__}.{create_or_ctor.__name__}{sig}",
                    stacklevel=2,
                    skip_file_prefixes=_LIBRARY_FRAMES,
                )

        # Optional: friendly arg check
        try:
            sig.bind_partial(**kw)
        except TypeError as err:
            raise TypeError(
                f"Invalid keyword(s) for {sub_cls.__name__}: {err}. "
                f"Expected signature: {sub_cls.__name__}.{create_or_ctor.__name__}{sig}"
            ) from None

        return factory_callable(**kw)
