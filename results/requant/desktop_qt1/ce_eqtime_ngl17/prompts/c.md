# c

**Prompt**

Write a C function `size_t count_words(const char *s)` that counts words separated by any whitespace, handling leading, trailing and repeated spaces, with a small main() that tests three cases.

**Answer** (161 s)

Certainly! Below is a C function `count_words` that counts the number of words in a given string, considering words to be sequences of characters separated by any whitespace. The function handles leading, trailing, and repeated spaces. Additionally, I've included a simple `main` function to test three cases.

```c
#include <stdio.h>
#include <ctype.h>

size_t count_words(const char *s) {
    if (s == NULL) return 0;

    size_t word_count = 0;
    int in_word = 0;

    while (*s != '\0') {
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
    const char *test1 = "Hello, world!";
    const char *test2 = "   Leading and trailing spaces   ";
    const char *test3 = "Multiple     spaces between words";

    printf("Test 1: '%s' -> %zu words\n", test1, count_words(test1));
    printf("Test 2: '%s' -> %zu words\n", test2, count_words(test2));
    printf("Test 3: '%s' -> %zu words\n", test3, count_words(test3));

    return 0;
}
```

### Explanation:
- **`count_words` Function**:
  - It takes a `const char *` as input and returns the number of words.
  - It uses a flag `in_word` to track whether it is currently inside a word.
  - It iterates through the string, checking each character.
  - If a whitespace character is encountered, it sets `in_word` to 0.
  - If a non-whitespace character is encountered and `in_word` is 0, it increments the `word_count` and sets `in_word` to 1.
  - This ensures that each sequence of non-whitespace characters (a word) is counted exactly once.

- **`main` Function**:
  - It tests the `count_words` function with three different strings:
    - A simple sentence without leading or trailing spaces.
    - A sentence with leading and trailing spaces.
    - A sentence with multiple spaces between words.
  - It prints the number of words found in each test case.

This implementation should correctly count the number of words in a string, handling various whitespace scenarios.
