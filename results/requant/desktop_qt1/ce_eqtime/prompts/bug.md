# bug

**Prompt**

This function should return the median of a list but is wrong. Find the bug, explain it in one sentence, and give the corrected function.
```python
def median(xs):
    xs.sort()
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2] + xs[n // 2 + 1]) / 2
```

**Answer** (30 s)

The bug is that the function does not correctly handle the case when the list has an even number of elements, as it should return the average of the two middle elements but currently returns only one of them. The corrected function is:
```python
def median(xs):
    xs.sort()
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2
```
