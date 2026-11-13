# lru

**Prompt**

Write a Python class LRUCache with get(key) and put(key, value) in O(1), capacity given at construction. Include a short docstring and three asserts that test it.

**Answer** (83 s)

 Here's a Python implementation of an LRU (Least Recently Used) Cache using a dictionary for storing the cache values and a doubly linked list to maintain the order of usage. The `get` and `put` operations are both O(1) due to the use of a dictionary for direct access and the doubly linked list for maintaining order.

```python
class Node:
    def __init__(self, key, value):
        self.key = key
        self.value = value
        self.prev = None
        self.next = None


class LRUCache:
    """
    LRUCache is a Least Recently Used (LRU) cache implementation.
    It supports get(key) and put(key, value) operations in O(1) time.
    The capacity is set during initialization.
    """

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache = {}  # Map key to node
        self.head = Node(0, 0)  # Dummy head
        self.tail = Node(0, 0)  # Dummy tail
        self.head.next = self.tail
        self.tail.prev = self.head

    def _remove(self, node):
        """Remove node from the linked list."""
        prev = node.prev
        nxt = node.next
        prev.next = nxt
        nxt.prev = prev

    def _add(self, node):
        """Add node right after head."""
        node.prev = self.head
        node.next = self.head.next
        self.head.next.prev = node
        self.head.next = node

    def get(self, key: int) -> int:
        """
        Get the value of the key if the key exists, otherwise return -1.
        """
        if key in self.cache:
            node = self.cache[key]
            self._remove(node)
            self._add(node)
            return node.value
        return -1

    def put(self, key: int, value: int) -> None:
        """
        Set or insert the value if the key is not already present.
        When the cache reaches its capacity, it should invalidate the least recently used item before inserting a new item.
        """
        if key in self.cache:
            self._remove(self.cache[key])
        node = Node(key, value)
        self._add(node)
        self.cache[key] = node
        if len(self.cache) > self.capacity:
            # Remove from the tail
            lru = self.tail.prev
            self._remove(lru)
            del self.cache[lru.key]


# Test cases
cache = LRUCache(2)

assert cache.get(1) == -1  # returns -1 (not found)
cache.put(1, 1)
cache.put(2, 2)
assert cache.get(1) == 1  # returns 1
cache.put(3, 3)  # evicts key 2
assert cache.get(2) == -1  # returns -1 (not found)
cache.put(4, 4)  # evicts key 1
assert cache.get(1) == -1  # returns -1 (not found)
assert cache.get(3) == 3  # returns 3
assert cache.get(4) == 4  # returns 4
```

This code defines an LRUCache class with the required `get` and `put` methods. The `Node` class is used to represent each item in the cache, and doubly linked list operations (`_remove` and `_add`) are used to manage the order of items based on their usage. The `get` method moves the accessed item to the front of the list, and the `put` method adds new items or updates existing ones, evicting the least recently used item if the capacity is exceeded. The test cases at the end ensure that the cache behaves as expected.
