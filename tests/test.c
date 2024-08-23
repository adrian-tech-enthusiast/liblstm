#include <stdio.h>
#include <stdlib.h>
#include "arithmetic_operations.h"

/**
 * Main function to control the flow of the program.
 *
 * @param int argc
 *   The number of command-line arguments.
 * @param char const *argv[]
 *   Array of command-line argument strings.
 *
 * @return int
 *   Returns 0 on successful execution, or a non-zero value if an error occurs.
 */
int main(int argc, char const *argv[]) {
  int count = 100;
  // Get the dataset.
  struct dataset *data = generate_arithmetic_operations_dataset(count);
  // Print the One hot encoded dataset.
  dataset_print(data, &data_entry_print_vector);
  // Clean up memory.
  dataset_destroy(data);
  // Return success status.
  return EXIT_SUCCESS;
}
