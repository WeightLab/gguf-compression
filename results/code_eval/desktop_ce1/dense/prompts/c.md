# c

**Prompt**

Write a C function `size_t count_words(const char *s)` that counts words separated by any whitespace, handling leading, trailing and repeated spaces, with a small main() that tests three cases.

**Answer** (175 s)

Certainly! Below is a C function `count_words` that counts the number of words in a given string, where words are separated by any whitespace. The function handles leading, trailing, and repeated spaces. Additionally, a small `main` function is provided to test the `count_words` function with three cases.

```c
#include <stdio.h>
#include <ctype.h>

size_t count_words(const char *s) {
    size_t word_count = 0;
    int in_word = 0;

    while (*s) {
        if (isspace((unsigned char)*s)) {
            in_word = 0;
        } else {
            if (!in_word) {
                word_count++;
                in_word = 1;
            }
        }
        s++;
    }

    return word_count;
}

int main() {
    const char *test1 = "Hello, World!";
    const char *test2 = "   Leading and trailing spaces   ";
    const char *test3 = "Multiple    spaces between words";

    printf("Test 1: '%s' -> %zu words\n", test1, count_words(test1));
    printf("Test 2: '%s' -> %zu words\n", test2, count_words(test2));
    printf("Test 3: '%s' -> %zu words\n", test3, count_words(test3));

    return 0;
}
```

### Explanation:
- **`count_words` Function:**
  - The function takes a constant character pointer `s` as input.
  - It initializes `word_count` to 0 and `in_word` to 0. `word_count` keeps track of the number of words, and `in_word` is a flag to indicate whether the current character is part of a word.
  - The function iterates through the string using a `while` loop.
  - If the current character is a whitespace (`isspace`), it sets `in_word` to 0, indicating that the current character is not part of a word.
  - If the current character is not a whitespace and `in_word` is 0, it increments `word_count` and sets `in_word` to 1, indicating that a new word has been found.
  - The loop continues until the end of the string is reached.

- **`main` Function:**
  - The `main` function tests the `count_words` function with three different strings:
    - `test1` is a simple string with two words.
    - `test2` has leading and trailing spaces.
    - `test3` has multiple spaces between words.
  - The results are printed to the console.

This implementation should correctly count the number of words in each test case, handling various whitespace scenarios.
