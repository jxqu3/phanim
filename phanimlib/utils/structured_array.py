from __future__ import annotations

import copy
import functools
import weakref
from contextlib import contextmanager

import numpy as np

from phanimlib import _phanim
from phanimlib._engine import storage as _storage
from phanimlib.utils.iterables import keep_larger
from phanimlib.utils.iterables import resize_array
from phanimlib.utils.iterables import resize_preserving_order
from phanimlib.utils.iterables import resize_with_interpolation
from phanimlib.utils.bezier import interpolate
from phanimlib.utils.paths import _ArcPath
from phanimlib.utils.transforms import place

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any, Callable, Iterator, Mapping, Sequence
    from phanimlib.typing import Self


@functools.lru_cache(maxsize=256)
def _blend_rules(dtype: np.dtype, special: tuple[tuple[str, Callable], ...]) -> _phanim.BlendRules:
    """How Rust is to blend arrays of this dtype, given the fields which are not just blended."""
    larger, paths = [], []
    for key, func in special:
        field, offset = dtype.fields[key][:2]
        if func is keep_larger:
            larger.append((offset, field.itemsize))
        else:
            paths.append((offset, func.native))
    return _phanim.BlendRules(dtype.itemsize, larger, paths)


class StructuredArray(object):
    """
    A structured numpy array laid out to match what a shader reads, and read from python as a
    dict of its fields.

    What a mobject holds for the gpu sits in an array like this, whether one value per point,
    as its data is, or one value for the whole of it, as its uniforms are. Either way the whole
    array is what gets sent, which is why the layout has to mirror what the shader declares,
    see Mobject.data_dtype and uniform_dtype.

    Three things come with holding it here rather than as a bare array. Every write is counted,
    so whatever has sent the array somewhere can tell whether what it sent is still what the
    array holds by keeping the count it saw, see version. Emptying the array remembers what was
    in it, so a mobject
    stripped of its points and given new ones keeps its style, see resize. And fields are read
    and written by name, rows by index.

    Reading hands back a view onto the array, so a write through one of those, as in

        mob.data["point"][::2] = new_points

    goes uncounted. Wrap such writes in

        with mob.data.being_written() as data:
            data["point"][::2] = new_points

    which counts them on the way out, rather than leaving it to whoever wrote them to
    remember. Assigning the whole field instead, mob.data["point"] = new_points, needs
    no such thing.
    """

    def __init__(self, dtype: np.dtype, length: int = 0):
        self._engine_handle: int | None = None
        self._engine_field: int | None = None
        self._engine_buffer_id: int | None = None
        self._engine_descriptor: str | None = None
        self._owner = None
        self._version: int = 1
        self.set_array(np.zeros(length, dtype=dtype))
        # What to fill in with when growing from nothing, see resize
        self.defaults: np.ndarray = np.ones(1, dtype=dtype)
        # What a blend between two other arrays comes to, settled by whoever knows the pair
        # rather than worked out again every frame, see prepare_interpolation. Until it is
        # settled an array blends, and blends a field at a time, that being the way which is
        # right whatever the two it blends between are laid out like.
        self.skip_interpolation = False
        self.blend_in_one_pass = False
        # Lets the timeline record such a blend as how it was made
        self._blend_ends: _phanim.BlendEnds | None = None
        # World points last asked for, see placed
        self._placed: tuple | None = None
        # What same_field last answered
        self._compared: tuple | None = None
        # Counted up by every write
        self.version = 1

    def same_field(self, key: str, other: StructuredArray, other_key: str) -> bool:
        """
        Whether a field holds what a field of another array does. Asked in every frame of
        an animation, so worked out only when either has been written to.
        """
        asked = (key, other_key, self.version, other.version)
        known = self._compared
        if known is None or known[0]() is not other or known[1] != asked:
            same = bool(np.array_equal(self.array[key], other.array[other_key]))
            known = self._compared = (weakref.ref(other), asked, same)
        return known[2]

    def placed(self, key: str, model: np.ndarray) -> np.ndarray:
        """
        A field of mesh points as a matrix places them in the world, read-only, and
        worked out again only when either has changed.
        """
        cache_key = (self.version, model.tobytes())
        if self._placed is None or self._placed[0] != cache_key:
            points = place(self.array[key], model)
            points.flags.writeable = False
            self._placed = (cache_key, points)
        return self._placed[1]

    @property
    def version(self) -> int:
        if self._engine_handle is not None:
            version = _storage.field_version(self)
            if version is not None:
                return int(version)
        return int(self._version)

    @version.setter
    def version(self, value: int) -> None:
        self._version = int(value)
        if self._engine_handle is not None:
            _storage.set_field_version(self, self._version)

    def _attach_to_engine(self, handle: int, field: int) -> None:
        """Copy this array into the mobject handle's canonical Rust buffer."""
        _storage.attach_array(self, handle, field)
        self._version = self.version

    def __getitem__(self, key: str | int | slice | np.ndarray) -> np.ndarray:
        return self.array[key]

    def __setitem__(self, key: str | int | slice | np.ndarray, value: Any) -> None:
        self.array[key] = value
        self.version += 1

    def __len__(self) -> int:
        return len(self.array)

    def __contains__(self, key: str) -> bool:
        return key in self.keys()

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())

    def __repr__(self) -> str:
        values = ", ".join(f"{key}={self[key]}" for key in self)
        return f"{type(self).__name__}({values})"

    def set_array(self, array: np.ndarray) -> None:
        """
        The array, along with the two ways of seeing the whole of it at once: every field as one
        run of floats, and the same as bytes, padding included.

        Made once here rather than where they are wanted, making a view costing more than the
        copy it is for, see SharedBuffer.put and StructuredArray.interpolate.
        """
        if self._engine_handle is not None:
            _storage.replace_array_bytes(self, np.asarray(array))
            return
        self.array: np.ndarray = array
        self.floats: np.ndarray = array.view(np.float32)
        self.bytes: np.ndarray = array.view(np.uint8)

    def note_change(self) -> None:
        """Says that the array was written to through a view onto it, which it cannot count"""
        self.version += 1

    @contextmanager
    def being_written(self) -> Iterator[np.ndarray]:
        """
        The rows, for writing into. Writes made through the view this hands back cannot be
        counted as they happen, so they are counted here on the way out, whether or not
        they all went through.

        What comes back is rows_or_defaults, since a style written while there are no
        points belongs in the row standing in for them.
        """
        try:
            yield self.rows_or_defaults
        finally:
            self.version += 1

    @property
    def dtype(self) -> np.dtype:
        return self.array.dtype

    def keys(self) -> Sequence[str]:
        # Padding, which a uniform block's alignment calls for, is named with a leading
        # underscore and is no part of what the array holds
        return tuple(
            name for name in self.array.dtype.names
            if not name.startswith("_")
        )

    def update(self, values: Mapping | None = None, **kwargs) -> None:
        """
        Fields the array has no room for are passed over, since one mobject's values
        are often handed to another which holds a different set of them.
        """
        # Asked for once, since the frame's uniforms are written like this every frame
        fields = self.keys()
        for source in (values, kwargs):
            if not source:
                continue
            for key in source:
                if key in fields:
                    self[key] = source[key]

    @property
    def rows_or_defaults(self) -> np.ndarray:
        """
        The rows held, or the row of defaults standing in for them while there are
        none, which is where a style read or written in the meantime belongs. Being the
        array itself, writing into what this hands back goes uncounted, so say so with
        note_change.
        """
        return self.array if len(self.array) else self.defaults

    def resize(
        self,
        length: int,
        resize_func: Callable[[np.ndarray, int], np.ndarray] = resize_array
    ) -> None:
        """
        Emptying the array keeps hold of its first row, and growing from empty starts
        from that row again, so that whatever a mobject was styled with survives having
        its points cleared and set afresh.
        """
        if length == 0:
            if len(self.array) > 0:
                self.defaults[:] = self.array[:1]
        elif len(self.array) == 0:
            self.set_array(self.defaults.copy())
        if self._engine_handle is not None:
            if resize_func is resize_array:
                _storage.resize_array(self, length, 0)
            elif resize_func is resize_preserving_order:
                _storage.resize_array(self, length, 1)
            elif resize_func is resize_with_interpolation:
                _storage.resize_array(self, length, 2)
            else:
                self.set_array(resize_func(self.array, length))
            self.version += 1
            return
        self.set_array(resize_func(self.array, length))
        self.version += 1

    def match(self, other: StructuredArray) -> None:
        """
        Takes on another's values, field by field where the two are laid out
        differently, e.g. because they belong to different kinds of mobject.
        """
        if self.dtype == other.dtype and len(self) == len(other):
            self.array[:] = other.array
            self.version += 1
        else:
            self.update(other)

    def prepare_interpolation(self, array1: StructuredArray, array2: StructuredArray) -> None:
        """
        Settles what a blend between these two comes to for as long as the pair stands:
        whether it has anything to say at all, and whether it can be made in one pass.

        Both are facts about the pair rather than about any one frame, and interpolate runs
        once per mobject per frame, so they are worked out here and read off there.
        """
        self.skip_interpolation = np.array_equal(array1.floats, array2.floats)
        self.blend_in_one_pass = (
            self.dtype == array1.dtype == array2.dtype
            and len(self) == len(array1) == len(array2)
        )
        self._blend_ends = None
        arrays = (self, array1, array2)
        if not self.skip_interpolation and self.blend_in_one_pass and all(
            getattr(array, "_engine_handle", None) is not None for array in arrays
        ):
            places = ((array._engine_handle, array._engine_field) for array in arrays)
            self._blend_ends = _phanim.timeline_blend_ends(*places, self.array.nbytes)

    def turn_off_interpolation_skip(self) -> None:
        self.skip_interpolation = False
        self.blend_in_one_pass = False
        self._blend_ends = None

    def interpolate(
        self,
        array1: StructuredArray,
        array2: StructuredArray,
        alpha: float,
        # A map from keys to alternate interpolation functions
        keys_to_alt_func: dict[str, Callable] | None = None
    ) -> None:
        """
        Takes on the blend of two others, every field at once.

        Laid out the same way, the three can be read as one flat run of floats and blended in
        a single pass. That is several times quicker than working field by field, each of
        those reaching across the array in strides rather than straight along it.

        Two different kinds of mobject are laid out differently, and then only what they have
        in common carries over, a field at a time. Which of the two it is was settled when the
        pair was, see prepare_interpolation.
        """
        if self.skip_interpolation:
            return

        if not self.blend_in_one_pass:
            if keys_to_alt_func is None:
                keys_to_alt_func = dict()
            for key in self:
                if key in array1 and key in array2:
                    func = keys_to_alt_func.get(key, interpolate)
                    self[key] = func(array1[key], array2[key], alpha)
            self.note_change()
            return

        # A path of the user's own is left to python, the rest is one call. The timeline
        # makes the same call again rather than store what came of it.
        special, own = [], []
        for key, func in (keys_to_alt_func or {}).items():
            native = func is keep_larger or isinstance(func, _ArcPath)
            (special if native else own).append((key, func))
        rules = _blend_rules(self.array.dtype, tuple(special))
        # A mobject can be animated towards itself
        left, right = (
            array.bytes.copy() if array is self else array.bytes for array in (array1, array2)
        )
        rules.blend(left, right, float(alpha), self.bytes)
        for key, func in own:
            self[key] = func(array1[key], array2[key], alpha)
        if self._blend_ends is not None and not own:
            self._blend_ends.note(rules, float(alpha))

        self.note_change()

    def __getstate__(self) -> dict:
        # A pickled array is an ordinary copy of the values. The engine buffer,
        # the handle and the owner keeping it alive are process-local, and
        # restoring the mobject writes the values back into a live buffer.
        state = self.__dict__.copy()
        for key in (
            "_engine_handle",
            "_engine_field",
            "_engine_buffer_id",
            "_owner",
            "_blend_ends",
            "_placed",
            "_compared",
        ):
            state[key] = None
        return state

    def copy(self) -> Self:
        result = copy.copy(self)
        result._engine_handle = None
        result._engine_field = None
        result._engine_buffer_id = None
        result._engine_descriptor = None
        result._owner = None
        result._blend_ends = None
        result._placed = None
        result._compared = None
        result._version = self.version
        result.set_array(self.array.copy())
        result.defaults = self.defaults.copy()
        # Counted on, so that a watcher carried over from what this was copied from finds it
        # different rather than taking its own array to be the one it has already seen
        result.version += 1
        return result

    def __deepcopy__(self, memo):
        result = self.copy()
        memo[id(self)] = result
        return result
