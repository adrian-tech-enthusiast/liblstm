#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <dataset.h>
#include "task.h"

/**
 * Range for generating sequence of random integers.
 */
#define MIN_VALUE 0
#define MAX_VALUE 1
/**
 * The length of each generated sequence.
 */
#define SEQUENCE_LENGTH 1

/** {@inheritdoc} */
int task_describe(const char *filename) {
  // Open the file in read mode ("r")
  FILE *file = fopen(filename, "r");
  if (file == NULL) {
    // If the file could not be opened, print an error message and return failure.
    fprintf(stderr, "Error: Failed to read the task description from '%s'.\n", filename);
    return EXIT_FAILURE;
  }
  // Buffer to store each line of the file
  char buffer[1024];
  // Read each line from the file until the end
  while (fgets(buffer, sizeof(buffer), file) != NULL) {
    // Print the current line to the console
    printf("%s", buffer);
  }
  // Check for reading errors (other than end-of-file)
  if (ferror(file)) {
    fprintf(stderr, "Error: Failed to read the task description from '%s'.\n", filename);
    fclose(file);
    return EXIT_FAILURE;
  }
  // Close the file
  fclose(file);
  // Return success status
  return EXIT_SUCCESS;
}

/**
 * Generates a random integer within a specified range [min, max].
 *
 * @param int min
 *   The minimum value of the generated integer.
 * @param int max
 *   The maximum value of the generated integer.
 *
 * @return int
 *   A randomly generated integer within the specified range [min, max].
 */
static int random_generate_integer(int min, int max) {
  // Generate number in range [min, max].
  return min + rand() % (max - min + 1);
}

/**
 * Generates a data row containing a sequence of random integers.
 *
 * This function creates a row of data where each entry contains a random integer value.
 * Both input and output entries in the row are populated with the same random values.
 * If any step in the process fails, all allocated resources are freed to prevent memory leaks.
 *
 * @param int length
 *   The length of the sequence (number of integers in the row).
 * @param int min
 *   The minimum random value.
 * @param int max
 *   The maximum random value.
 *
 * @return struct data_row*
 *   Returns a pointer to the generated data row. Returns NULL if an error occurs.
 */
static struct data_row *random_generate_sequence_row(int length, int min, int max) {
  // Create a new data row.
  struct data_row *row = data_row_create();
  if (row == NULL) {
    // Failed to create data row, return NULL.
    return NULL;
  }
  // Allocate space for the input entries.
  row->inputs = data_entries_create(length);
  if (row->inputs == NULL) {
    data_row_destroy(row);
    return NULL;
  }
  // Allocate space for the output entries.
  row->outputs = data_entries_create(length);
  if (row->outputs == NULL) {
    data_row_destroy(row);
    return NULL;
  }
  // Generate a sequence of random integers and add them to the row.
  for (int i = 0; i < length; i++) {
    int value = random_generate_integer(min, max);
    // Create and set the input entry.
    struct data_entry *input_entry = data_entry_create_int(value);
    if (input_entry == NULL) {
      data_row_destroy(row);
      return NULL;
    }
    row->inputs->entries[i] = input_entry;
    // Create and set the output entry.
    struct data_entry *output_entry = data_entry_create_int(value);
    if (output_entry == NULL) {
      data_row_destroy(row);
      return NULL;
    }
    row->outputs->entries[i] = output_entry;
  }
  // Return the newly created and populated data row.
  return row;
}

/**
 * Generates a dataset of random integer sequences.
 *
 * This function creates a dataset with a specified number of rows, each containing
 * a sequence of random integers. Each row has its own set of input and output entries.
 *
 * @param int count
 *   The number of sequences (rows) to generate in the dataset.
 * @param int length
 *   The length of each sequence (number of integers per row).
 * @param int min
 *   The minimum possible value for the random integers.
 * @param int max
 *   The maximum possible value for the random integers.
 *
 * @return struct dataset*
 *   Returns a pointer to the generated dataset. Returns NULL if an error occurs.
 */
static struct dataset *random_generate_dataset(int count, int length, int min, int max) {
  // Allocate memory for a new dataset structure.
  struct dataset *data = dataset_create();
  if (data == NULL) {
    // Return NULL if dataset creation fails.
    return NULL;
  }
  // Seed the random number generator using the current time to ensure different sequences.
  time_t now = time(NULL);
  srand((unsigned int)now);
  // Create rows with random integer values and their sums.
  for (int i = 0; i < count; i++) {
    // Generate a new data row with two random input integers and their sum as output.
    struct data_row *row = random_generate_sequence_row(length, min, max);
    if (row == NULL) {
      // If row creation fails, destroy the dataset and return NULL to avoid memory leaks.
      dataset_destroy(data);
      return NULL;
    }
    // Append the generated row to the dataset.
    if (dataset_append_row(data, row) != 0) {
      // If appending the row fails, clean up by destroying the row and dataset.
      data_row_destroy(row);
      dataset_destroy(data);
      return NULL;
    }
  }
  // Return the populated dataset containing the generated rows.
  return data;
}

/** {@inheritdoc} */
struct dataset *task_dataset(int count) {
  return random_generate_dataset(count, SEQUENCE_LENGTH, MIN_VALUE, MAX_VALUE);
}

/** {@inheritdoc} */
struct dataset *task_dataset_one_hot_encode(struct dataset *int_dataset) {
  // Convert the integer dataset to a string dataset.
  struct dataset *string_dataset = dataset_string_encode(int_dataset);
  if (string_dataset == NULL) {
    return NULL;
  }
  // Define the list of supported tokens to prepare for encoding.
  char tokens[] = {'0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '\0'};
  int tokens_size = strlen(tokens);
  // Convert the string dataset to an integer-encoded dataset.
  struct dataset *int_encoded_dataset = dataset_int_encode(string_dataset, tokens, tokens_size);
  if (int_encoded_dataset == NULL) {
    dataset_destroy(string_dataset);
    return NULL;
  }
  // Convert the integer indices into one-hot encoded vectors.
  struct dataset *one_hot_encoded_dataset = dataset_one_hot_encode(int_encoded_dataset, tokens_size);
  if (one_hot_encoded_dataset == NULL) {
    dataset_destroy(string_dataset);
    dataset_destroy(int_encoded_dataset);
    return NULL;
  }
  // Clean up memory of intermediate datasets.
  dataset_destroy(string_dataset);
  dataset_destroy(int_encoded_dataset);
  // Return the one-hot encoded dataset.
  return one_hot_encoded_dataset;
}
