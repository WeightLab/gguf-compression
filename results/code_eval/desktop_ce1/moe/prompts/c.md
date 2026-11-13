# c

**Prompt**

Write a C function `size_t count_words(const char *s)` that counts words separated by any whitespace, handling leading, trailing and repeated spaces, with a small main() that tests three cases.

**Answer** (52 s)

 To create a C function `size_t count_words(const char *s)` that counts words separated by any whitespace, we need to handle leading, trailing, and repeated spaces. Here's a step-by-step approach to achieve this:

1. **Initialize a counter**: This will keep track of the number of words.
2. **Handle leading spaces**: Skip over any leading spaces.
3. **Handle words**: Count words separated by spaces.
4. **Handle trailing spaces**: Ensure that trailing spaces do not affect the count.

Here's the implementation:

```c
#include <stdio.h>
#include <ctype.h>
#include <stdbool.h>

size_t count_words(const char *s) {
    size_t count = 0;
    bool in_word = false;

    while (*s != '\0') {
        if (!isspace((unsigned char)*s)) {
            if (!in_word) {
                count++;
                in_word = true;
            }
        } else {
            in_word = false;
        }
        s++;
    }

    return count;
}

int main() {
    // Test cases
    const char *test1 = "Hello world";
    const char *test2 = "   Hello   world   ";
    const char *test3 = "   Hello   world   !   ";

    printf("Test 1: \"%s\" -> %zu words\n", test1, count_words(test1)); // Expected output: 2
    printf("Test 2: \"%s\" -> %zu words\n", test2, count_words(test2)); // Expected output: 2
    printf("Test 3: \"%s\" -> %zu words\n", test3, count_words(test3)); // Expected output: 3

    return 0;
}
```

### Explanation:

1. **Initialization**:
   - `count` is initialized to 0 to count the number of words.
   - `in_word` is a boolean flag to track whether we are currently inside a word.

2. **Loop through the string**:
   - The loop continues until the end of the string (`*s != '\0'`).
   - `isspace((unsigned char)*s)` checks if the current character is a whitespace.
   - If the character is not a space and we are not already inside a word (`!in_word`), it means we have encountered a new word, so we increment the `count` and set `in_word` to `true`.
   - If the character is a space, we set `in_word` to `false` because we are outside a word.

3. **Main function**:
   - Three test cases are provided to test the function with different scenarios: leading, trailing, and repeated spaces.
   - The `count_words` function is called with each test case, and the result is printed.

This implementation ensures that leading, trailing, and repeated spaces are handled correctly, and it counts the number of words accurately.
