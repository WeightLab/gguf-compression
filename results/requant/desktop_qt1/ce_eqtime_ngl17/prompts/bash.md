# bash

**Prompt**

Write a bash script that finds the 10 largest files under a directory given as the first argument, prints size in MiB and path, and exits with an error message if the argument is missing.

**Answer** (152 s)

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
  echo "Error: The provided argument is not a valid directory."
  exit 1
fi

# Find the 10 largest files and print their sizes in MiB and paths
find "$directory" -type f -exec du -h --block-size=1M {} + | sort -rh | head -n 10 | awk '{print $1, $2}'
```

### Explanation:
- **Argument Check**: The script first checks if the directory argument is provided. If not, it prints an error message and exits with a status code of 1.
- **Directory Validation**: It then checks if the provided argument is a valid directory using the `-d` test.
- **Finding Largest Files**: The `find` command is used to locate all files (`-type f`) under the specified directory. The `-exec` option runs `du` on each file to get its size in human-readable format with a block size of 1 MiB (`--block-size=1M`).
- **Sorting and Limiting**: The output is piped through `sort -rh` to sort the files by size in reverse order (largest first). `head -n 10` limits the output to the top 10 largest files.
- **Formatting Output**: Finally, `awk` is used to format the output to show only the size and path.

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
