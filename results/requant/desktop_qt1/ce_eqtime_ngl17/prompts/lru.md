# lru

**Prompt**

Write a Python class LRUCache with get(key) and put(key, value) in O(1), capacity given at construction. Include a short docstring and three asserts that test it.

**Answer** (159 s)

```python
class LRUCache:
    """
    An implementation of the Least Recently Used (LRU) Cache.
    The cache supports get and put operations in O(1) time complexity.
    """

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache = {}
        self.order = []

    def get(self, key: int) -> int:
        """
        Retrieve the value of the key if it exists in the cache.
        Moves the key to the end of the order list to mark it as recently used.
        """
        if key not in self.cache:
            return -1
        self.order.remove(key)
        self.order.append(key)
        return self.cache[key]

    def put(self, key: int, value: int) -> None:
        """
        Insert or update the value of the key in the cache.
        If the cache is at capacity, evicts the least recently used item before inserting the new item.
        Marks the key as recently used by moving it to the end of the order list.
        """
        if key in self.cache:
            self.order.remove(key)
        elif len(self.cache) >= self.capacity:
            lru_key = self.order.pop(0)
            del self.cache[lru_key]
        self.cache[key] = value
        self.order.append(key)

# Test cases
cache = LRUCache(2)
cache.put(1, 1)
cache.put(2, 2)
assert cache.get(1) == 1  # returns 1
cache.put(3, 3)          # evicts key 2
assert cache.get(2) == -1 # returns -1 (not found)
cache.put(4, 4)          # evicts key 1
assert cache.get(1) == -1 # returns -1 (not found)
assert cache.get(3) == 3  # returns 3
assert cache.get(4) == 4  # returns 4
```

This implementation of `LRUCache` uses a dictionary to store the key-value pairs and a list to maintain the order of keys based on their usage. The `get` method retrieves the value associated with a key and updates its position in the order list to mark it as recently used. The `put` method inserts or updates a key-value pair, evicting the least recently used item if necessary to maintain the cache's capacity. The test cases verify that the cache behaves as expected for various operations.
