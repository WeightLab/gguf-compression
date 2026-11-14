# bash

**Prompt**

Write a bash script that finds the 10 largest files under a directory given as the first argument, prints size in MiB and path, and exits with an error message if the argument is missing.

**Answer** (160 s)

Certainly! Below is a bash script that accomplishes the task of finding the 10 largest files under a specified directory, printing their sizes in MiB along with their paths. If the directory argument is missing, it will exit with an error message.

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

# Find the 10 largest files, print size in MiB and path
find "$directory" -type f -exec du -h --block-size=MiB {} + | sort -rh | head -n 10 | awk '{print $1, $2}'
```

### Explanation:
1. **Argument Check**: The script first checks if the directory argument is provided. If not, it prints an error message and exits with a status code of 1.
2. **Directory Validation**: It then checks if the provided argument is a valid directory. If not, it prints an error message and exits.
3. **Finding Largest Files**:
   - `find "$directory" -type f`: Finds all files (`-type f`) under the specified directory.
   - `-exec du -h --block-size=MiB {} +`: Executes `du` (disk usage) on each file, displaying the size in human-readable format (`-h`) with a block size of MiB (`--block-size=MiB`).
   - `sort -rh`: Sorts the output in reverse order (`-r`) by size (`-h` for human-readable sorting).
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

This will output the 10 largest files in the specified directory, showing their sizes in MiB and paths.
