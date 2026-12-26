from __future__ import annotations

import builtins
from contextlib import contextmanager
import importlib
import importlib.util
import os
import sys
import sysconfig

from phanimlib.config import manim_config
from phanimlib.logger import log

Module = importlib.util.types.ModuleType


class ModuleLoader:
    """
    Utility class to load a module from a file and handle its imports.

    Most parts of this class are only needed for the reload functionality,
    while the `get_module` method is the main entry point to import a module.
    """

    @staticmethod
    def get_module(file_name: str | None, is_during_reload=False) -> Module | None:
        """
        Imports a module from a file and returns it.

        During reload (when the user calls `reload()` in the IPython shell), we
        also track the imported modules and reload the ones that changed (they
        would be cached otherwise). See the reload_manager where the reload
        parameter is set.

        Note that when reloading a module the source may be executed twice:
        1. To track the imports
        2. Again, only if a module it had not imported before was actually
           reloaded, so names imported from it are rebound.
        """
        if file_name is None:
            return None

        module_name = os.path.splitext(os.path.normpath(file_name))[0].replace(os.sep, ".")
        spec = importlib.util.spec_from_file_location(module_name, file_name)
        module = importlib.util.module_from_spec(spec)

        # Known already if running the file fails, so that saving it again is noticed
        ModuleLoader._scene_module = module
        if is_during_reload:
            # What it imported before is reloaded first, since it may ask for a name which
            # was added to one of them in the same save
            reloaded_modules_tracker: dict[str, bool] = {}
            known_modules = ModuleLoader._imports.get(module_name, set())
            ModuleLoader._reload_modules(set(known_modules), reloaded_modules_tracker)
            up_to_date = set(reloaded_modules_tracker)
            with ModuleLoader._track_imports() as imported_modules:
                log.debug('Reloading module "%s"', module_name)
                ModuleLoader._exec_module_from_source(spec, module)
            changed = ModuleLoader._reload_modules(
                imported_modules - up_to_date, reloaded_modules_tracker,
            )
            if changed:
                ModuleLoader._exec_module_from_source(spec, module)
        else:
            with ModuleLoader._track_imports():
                spec.loader.exec_module(module)
        return module

    # The scene file as it was loaded last
    _scene_module: Module | None = None
    # What the source of each module was seen to import, by module name. Kept, since a
    # module which is not run again does not import anything again.
    _imports: dict[str, set[str]] = {}

    @staticmethod
    def get_source_files() -> list[str]:
        """
        The scene file and the source files of all user modules it imported, directly or
        not. These are the modules a reload looks at.
        """
        module = ModuleLoader._scene_module
        if module is None:
            return []
        files = [os.path.abspath(module.__file__)]
        seen: set[str] = set()
        remaining = ModuleLoader._get_imported_modules(module)
        while remaining:
            name = remaining.pop()
            if name in seen:
                continue
            seen.add(name)
            imported = sys.modules[name]
            if not ModuleLoader._is_reloadable(imported):
                continue
            files.append(os.path.abspath(imported.__file__))
            remaining |= ModuleLoader._get_imported_modules(imported)
        return files

    @staticmethod
    def _exec_module_from_source(spec, module: Module) -> None:
        """Execute current source directly so rapid saves cannot hit a stale .pyc file."""
        source = spec.loader.get_source(spec.name)
        if source is None:
            spec.loader.exec_module(module)
            return
        exec(compile(source, spec.origin, "exec"), module.__dict__)

    @staticmethod
    @contextmanager
    def _track_imports():
        """
        Yields a set which collects the names of all modules imported meanwhile, and notes
        in _imports which module imported them.

        This is achieved by replacing the __import__ function with a custom one
        that tracks the imported modules. At the end, the original __import__
        built-in function is restored.
        """
        imported_modules: set[str] = set()
        original_import = builtins.__import__

        def tracked_import(name, globals=None, locals=None, fromlist=(), level=0):
            """
            Custom __import__ function that does exactly the same as the original
            one, but also tracks the imported modules by means of adding their
            names to a set.
            """
            result = original_import(name, globals, locals, fromlist, level)
            package = (globals or {}).get("__package__")
            if level > 0 and package:
                # The name is relative to the package of the importing module
                name = importlib.util.resolve_name("." * level + name, package)
            names = {name, *(f"{name}.{item}" for item in fromlist or ())}
            names.intersection_update(sys.modules)
            imported_modules.update(names)
            importer = (globals or {}).get("__name__")
            if importer is not None:
                ModuleLoader._imports.setdefault(importer, set()).update(names)
            return result

        builtins.__import__ = tracked_import
        try:
            yield imported_modules
        finally:
            builtins.__import__ = original_import

    @staticmethod
    def _reload_modules(modules: set[str], reloaded_modules_tracker: dict[str, bool]) -> bool:
        """
        Reloads the changed modules among the given ones.

        We skip modules that are not user-defined (see `is_user_defined_module()`).
        Returns whether any module was reloaded.
        """
        changed = False
        for mod in modules:
            if mod in reloaded_modules_tracker:
                changed = reloaded_modules_tracker[mod] or changed
                continue

            if not ModuleLoader._is_user_defined_module(mod):
                continue

            module = sys.modules[mod]
            changed = ModuleLoader._deep_reload(module, reloaded_modules_tracker) or changed
        return changed

    @staticmethod
    def _is_user_defined_module(mod: str) -> bool:
        """
        Returns whether the given module is user-defined or not.

        A module is considered user-defined if
        - it is not part of the standard library
        - AND it is not an external library (site-packages or dist-packages)
        """
        if mod not in sys.modules:
            return False

        if mod in sys.builtin_module_names:
            return False

        module = sys.modules[mod]
        module_path = getattr(module, "__file__", None)
        return module_path is not None and ModuleLoader._is_user_file(module_path)

    @staticmethod
    def _is_user_file(module_path: str) -> bool:
        """Whether a source file is neither from an external library nor from the standard one."""
        module_path = os.path.abspath(module_path)

        # External libraries (site-packages or dist-packages), e.g. numpy
        if "site-packages" in module_path or "dist-packages" in module_path:
            return False

        # Standard lib
        standard_lib_path = sysconfig.get_path("stdlib")
        if module_path.startswith(standard_lib_path):
            return False

        return True

    @staticmethod
    def _is_reloadable(module: Module) -> bool:
        """Whether a user-defined module may be reloaded."""
        if manim_config.ignore_phanimlib_modules_on_reload and module.__name__.startswith("phanimlib"):
            return False
        # We don't want to reload global manim_config
        return not module.__name__.startswith("phanimlib.config")

    @staticmethod
    def _get_imported_modules(module: Module) -> set[str]:
        """Names of the user-defined modules a module imported, or has something from."""
        names = set(ModuleLoader._imports.get(module.__name__, ()))
        for value in list(module.__dict__.values()):
            if isinstance(value, Module):
                names.add(value.__name__)
            else:
                # Also modules that a class or function is part of
                # e.g. when importing `from custom_module import CustomClass`
                names.add(getattr(value, "__module__", None))
        return {
            name for name in names
            if isinstance(name, str)
            and name != module.__name__
            and ModuleLoader._is_user_defined_module(name)
        }

    # Source signature last seen for each user module, so unchanged ones are
    # not reloaded again on the next save.
    _module_signatures: dict[str, tuple[int, int]] = {}

    @staticmethod
    def _module_changed(module_name: str) -> bool:
        """Whether the module's source file changed since the last check.

        The first check of a module counts as changed, so a module seen for the
        first time is reloaded as before.
        """
        module = sys.modules.get(module_name)
        path = getattr(module, "__file__", None) if module is not None else None
        if path is None:
            return True
        try:
            stat = os.stat(path)
        except OSError:
            return True
        signature = (stat.st_mtime_ns, stat.st_size)
        previous = ModuleLoader._module_signatures.get(module_name)
        ModuleLoader._module_signatures[module_name] = signature
        return previous != signature

    @staticmethod
    def _deep_reload(module: Module, reloaded_modules_tracker: dict[str, bool]) -> bool:
        """
        Recursively reloads modules imported by the given module.

        Only user-defined modules are reloaded, see `is_user_defined_module()`,
        and only when their source changed. Returns whether anything under
        this module was reloaded.
        """
        if not ModuleLoader._is_reloadable(module):
            return False

        if not hasattr(module, "__dict__"):
            return False

        # Prevent reloading the same module multiple times, and remember what
        # was decided about it. The placeholder breaks import cycles.
        name = module.__name__
        if name in reloaded_modules_tracker:
            return reloaded_modules_tracker[name]
        reloaded_modules_tracker[name] = False

        changed = ModuleLoader._module_changed(name)

        # Recurse for all imported modules
        for imported_name in ModuleLoader._get_imported_modules(module):
            changed = (
                ModuleLoader._deep_reload(sys.modules[imported_name], reloaded_modules_tracker)
                or changed
            )

        if changed:
            log.debug('Reloading module "%s"', name)
            try:
                ModuleLoader._reload_module(module)
            except BaseException:
                # Not up to date, so the next reload has to try again
                ModuleLoader._module_signatures.pop(name, None)
                raise
        reloaded_modules_tracker[name] = changed
        return changed

    @staticmethod
    def _reload_module(module: Module) -> None:
        """Reload a module from its source, avoiding a stale .pyc.

        importlib.reload goes through the source loader's bytecode cache, which
        can still hold the old code when a file is saved twice in one second
        with the same size. The scene file is executed from source for the same
        reason, see _exec_module_from_source.
        """
        spec = getattr(module, "__spec__", None)
        loader = getattr(spec, "loader", None) if spec is not None else None
        if loader is None:
            importlib.reload(module)
            return
        try:
            source = loader.get_source(spec.name)
        except Exception:
            source = None
        if source is None:
            importlib.reload(module)
            return
        filename = spec.origin or getattr(module, "__file__", spec.name)
        exec(compile(source, filename, "exec"), module.__dict__)
