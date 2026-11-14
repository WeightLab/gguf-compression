# c

**Prompt**

Write a C function `size_t count_words(const char *s)` that counts words separated by any whitespace, handling leading, trailing and repeated spaces, with a small main() that tests three cases.

**Answer** (168 s)

Certainly! Below is a C function `count_words` that counts the number of words in a given string, where words are separated by any whitespace. The function handles leading, trailing, and repeated spaces. Additionally, I've included a simple `main` function to test the `count_words` function with three cases.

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
  - It initializes `word_count` to 0 and `in_word` to 0.
  - It iterates through each character in the string `s`.
  - If the character is a whitespace (`isspace`), it sets `in_word` to 0, indicating that we are not currently inside a word.
  - If the character is not a whitespace and `in_word` is 0, it increments `word_count` and sets `in_word` to 1, indicating that we have entered a new word.
  - The function returns the total count of words.

- **`main` Function**:
  - It tests the `count_words` function with three different strings:
    - A simple sentence without leading or trailing spaces.
    - A sentence with leading and trailing spaces.
    - A sentence with multiple spaces between words.
  - It prints the number of words for each test case.

This code should work correctly for counting words in a string, handling various whitespace scenarios.
