# bash

**Prompt**

Write a bash script that finds the 10 largest files under a directory given as the first argument, prints size in MiB and path, and exits with an error message if the argument is missing.

**Answer** (54 s)

 Here's a bash script that accomplishes the task you described. This script will find the 10 largest files under a directory given as the first argument, print the size in MiB and path, and exit with an error message if the argument is missing.

```bash
#!/bin/bash

# Check if the directory argument is provided
if [ -z "$1" ]; then
  echo "Error: Directory argument is missing."
  exit 1
fi

# Directory to search for files
DIRECTORY=$1

# Find the 10 largest files in the directory and its subdirectories
# Sort by size in bytes, then print the path and size in MiB
find "$DIRECTORY" -type f -exec ls -lh {} + | awk '{print $5, $9}' | sort -k1,1nr | head -n 10 | awk '
{
  size=$1
  # Convert size from bytes to MiB
  size_mb = size / (1024 * 1024)
  printf "%0.2f MiB %s\n", size_mb, $2
}'
```

### Explanation:
1. **Check if the directory argument is provided**: The script first checks if the first argument (the directory) is missing using `-z "$1"`. If it is missing, the script prints an error message and exits with a status code of 1.

2. **Set the directory variable**: The directory to search for files is set to the first argument.

3. **Find the largest files**: The `find` command is used to locate files under the given directory. The `-type f` option ensures that only files are considered, not directories. The `-exec ls -lh {} +` command lists each file with its size in a human-readable format (`ls -lh`), and the output is piped to `awk`.

4. **Sort and format the output**: The `awk` command processes the output of `find` to extract the size and path of each file. The `sort -k1,1nr` command sorts the files by size in bytes in descending order. The `head -n 10` command limits the output to the top 10 largest files. Finally, another `awk` command formats the size from bytes to MiB (using `size / (1024 * 1024)` for the conversion) and prints the size and path.

### Usage:
To use this script, save it to a file (e.g., `largest_files.sh`), make it executable (`chmod +x largest_files.sh`), and run it with the directory path as an argument:

```bash
./largest_files.sh /path/to/directory
```

This will output the 10 largest files in the specified directory, showing their sizes in MiB and their paths.
