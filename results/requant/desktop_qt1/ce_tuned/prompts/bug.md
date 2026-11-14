# bug

**Prompt**

This function should return the median of a list but is wrong. Find the bug, explain it in one sentence, and give the corrected function.
```python
def median(xs):
    xs.sort()
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2] + xs[n // 2 + 1]) / 2
```

**Answer** (38 s)

The bug is that the function does not handle the case when the list is empty, which will cause an `IndexError`. The corrected function should return `None` or raise an exception when the input list is empty. Here's the corrected function:

```python
def median(xs):
    if not xs:
        raise ValueError("The list is empty")
    xs.sort()
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2] + xs[n // 2 + 1]) / 2
```
