# bash

**Prompt**

Write a bash script that finds the 10 largest files under a directory given as the first argument, prints size in MiB and path, and exits with an error message if the argument is missing.

**Answer** (165 s)

Certainly! Below is a bash script that accomplishes the task of finding the 10 largest files under a specified directory, printing their sizes in MiB along with their paths. The script also checks if the directory argument is provided and exits with an error message if it is missing.

```bash
#!/bin/bash

# Check if the directory argument is provided
if [ -z "$1" ]; then
  echo "Error: Directory argument is missing."
  exit 1
fi

# Assign the first argument to a variable
directory="$1"

# Check if the provided argument is a valid directory
if [ ! -d "$directory" ]; then
  echo "Error: '$directory' is not a valid directory."
  exit 1
fi

# Find the 10 largest files and print their sizes in MiB and paths
find "$directory" -type f -exec du -h --max-depth=1 {} + | sort -hr | head -n 10 | awk '{print $1, $2}'
```

### Explanation:
1. **Argument Check**: The script first checks if the directory argument is provided. If not, it prints an error message and exits with a status code of 1.
2. **Directory Validation**: It then checks if the provided argument is a valid directory. If not, it prints an error message and exits.
3. **Finding Largest Files**:
   - `find "$directory" -type f`: Finds all files (`-type f`) under the specified directory.
   - `-exec du -h --max-depth=1 {} +`: Executes the `du` command on each file to get their sizes in a human-readable format (`-h`). The `--max-depth=1` option ensures that `du` does not recurse into subdirectories.
   - `sort -hr`: Sorts the output in human-readable format (`-h`) in reverse order (`-r`), so the largest files come first.
   - `head -n 10`: Limits the output to the top 10 entries.
   - `awk '{print $1, $2}'`: Formats the output to show only the size and path.

### Usage:
Save the script to a file, for example, `find_largest_files.sh`, and make it executable:

```bash
chmod +x find_largest_files.sh
```

Run the script with the directory as an argument:

```bash
./find_largest_files.sh /path/to/directory
```

This will print the sizes in MiB and paths of the 10 largest files under the specified directory.
