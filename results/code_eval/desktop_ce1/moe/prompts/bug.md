# bug

**Prompt**

This function should return the median of a list but is wrong. Find the bug, explain it in one sentence, and give the corrected function.
```python
def median(xs):
    xs.sort()
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2] + xs[n // 2 + 1]) / 2
```

**Answer** (15 s)

 The bug in the function is that it incorrectly calculates the median for a list with an even number of elements. When the list has an even number of elements, the median is the average of the two middle numbers, not the two middle numbers themselves.

Corrected function:
```python
def median(xs):
    xs.sort()
    n = len(xs)
    if n % 2:
        return xs[n // 2]
    else:
        return (xs[n // 2 - 1] + xs[n // 2]) / 2
```

Explanation: The corrected function checks if the length of the list is odd or even. If it's odd, it returns the middle element directly. If it's even, it calculates the average of the two middle elements.
