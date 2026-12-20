import gc
import unittest
import weakref

from phanimlib import _phanim
from phanimlib.mobject.geometry import Square
from phanimlib.mobject.types.vectorized_mobject import VMobject


class EngineStorageTests(unittest.TestCase):
    def tearDown(self):
        gc.collect()

    def build_tree(self):
        parent = VMobject()
        children = [Square(side_length=0.2) for _ in range(3)]
        parent.add(*children)
        handles = [parent._engine_handle] + [
            child._engine_handle for child in children
        ]
        buffer_ids = [
            array._engine_buffer_id
            for node in [parent, *children]
            for array in (node.data, node.uniforms)
        ]
        return parent, children, handles, buffer_ids

    def test_unreachable_tree_releases_engine_handles(self):
        parent, children, handles, buffer_ids = self.build_tree()
        for handle in handles:
            self.assertTrue(_phanim.storage_handle_exists(handle))
        for buffer_id in buffer_ids:
            self.assertIsNotNone(_phanim.storage_buffer_len(buffer_id))
        del parent, children
        gc.collect()
        gc.collect()
        for handle in handles:
            self.assertFalse(_phanim.storage_handle_exists(handle))
        for buffer_id in buffer_ids:
            self.assertIsNone(_phanim.storage_buffer_len(buffer_id))

    def test_parent_keeps_children_alive_and_removal_releases_them(self):
        parent, children, handles, _buffer_ids = self.build_tree()
        child = children[1]
        child_handle = handles[2]
        child_ref = weakref.ref(child)
        del children, child
        gc.collect()
        self.assertIsNotNone(child_ref())
        self.assertTrue(_phanim.storage_handle_exists(child_handle))
        self.assertEqual(list(parent.submobjects)[1]._engine_handle, child_handle)

        parent.remove(parent.submobjects[1])
        gc.collect()
        gc.collect()
        self.assertIsNone(child_ref())
        self.assertFalse(_phanim.storage_handle_exists(child_handle))

    def test_tree_proxy_mutations_keep_links_in_order(self):
        parent = VMobject()
        children = [Square(side_length=0.2) for _ in range(4)]
        parent.submobjects.extend(children)
        self.assertEqual(list(parent.submobjects), children)
        for child in children:
            self.assertEqual(list(child.parents), [parent])
            self.assertIn(child, parent.submobjects)

        inserted = VMobject()
        parent.submobjects.insert(1, inserted)
        self.assertEqual(
            list(parent.submobjects),
            [children[0], inserted, children[1], children[2], children[3]],
        )
        self.assertEqual(list(inserted.parents), [parent])

        replacement = VMobject()
        parent.submobjects[2] = replacement
        self.assertEqual(list(children[1].parents), [])
        self.assertEqual(list(replacement.parents), [parent])
        self.assertIs(parent.submobjects.pop(0), children[0])
        self.assertEqual(list(children[0].parents), [])
        parent.submobjects.remove(children[3])
        self.assertEqual(list(children[3].parents), [])
        self.assertEqual(list(parent.submobjects), [inserted, replacement, children[2]])

        other_parent = VMobject()
        inserted.parents.append(other_parent)
        self.assertIn(inserted, other_parent.submobjects)
        inserted.parents.remove(other_parent)
        self.assertNotIn(inserted, other_parent.submobjects)

        parent.submobjects.clear()
        for child in (inserted, replacement, children[2]):
            self.assertEqual(list(child.parents), [])

    def test_deepcopy_and_serialize_keep_tree_links(self):
        parent = VMobject()
        children = [Square(side_length=0.2) for _ in range(2)]
        parent.add(*children)

        copied = parent.deepcopy()
        self.assertEqual(len(copied.submobjects), 2)
        for child in copied.submobjects:
            self.assertEqual(list(child.parents), [copied])
        for child in children:
            self.assertEqual(list(child.parents), [parent])

        blob = parent.serialize()
        self.assertIsInstance(blob, bytes)
        restored = VMobject().deserialize(blob)
        self.assertEqual(len(restored.data), len(parent.data))

    def test_child_keeps_parent_links_until_tree_is_collected(self):
        parent, children, handles, _buffer_ids = self.build_tree()
        parent_ref = weakref.ref(parent)
        child = children[0]
        del parent, children
        gc.collect()
        self.assertIsNotNone(parent_ref())
        self.assertEqual(list(child.parents)[0]._engine_handle, handles[0])
        del child
        gc.collect()
        gc.collect()
        self.assertIsNone(parent_ref())
        for handle in handles:
            self.assertFalse(_phanim.storage_handle_exists(handle))

    def test_replace_submobject_at_last_index(self):
        parent = VMobject()
        children = [Square(side_length=0.2) for _ in range(3)]
        parent.add(*children)

        replacement = VMobject()
        parent.replace_submobject(2, replacement)

        self.assertEqual(
            list(parent.submobjects), [children[0], children[1], replacement],
        )
        self.assertNotIn(parent, children[2].parents)
        self.assertIn(parent, replacement.parents)

    def test_self_links_are_rejected_and_family_handles_cycles(self):
        parent = VMobject()
        parent.submobjects.append(parent)
        parent.parents.append(parent)
        self.assertNotIn(parent, parent.submobjects)
        self.assertNotIn(parent, parent.parents)
        self.assertEqual(parent.get_family(), [parent])

        a = VMobject()
        b = VMobject()
        # Link through the proxies: Mobject.add() refreshes ancestors
        # recursively and is not meant for building a cycle.
        a.submobjects.append(b)
        b.submobjects.append(a)
        self.assertEqual(a.get_family(), [a, b])
        self.assertEqual(b.get_family(), [b, a])


if __name__ == "__main__":
    unittest.main()
