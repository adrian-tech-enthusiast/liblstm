#include <stdio.h>
#include <allocator.h>
#include <filehelper.h>
#include "../include/lstm.h"

/** {@inheritdoc} */
struct lstm_cell *lstm_file_open(const char *filepath) {
  if (filepath == NULL) {
    fprintf(stderr, "Error: The provided filepath is invalid.\n");
    return NULL;
  }
  // Read the file content.
  char *data = file_get_contents(filepath);
  if (data == NULL) {
    fprintf(stderr, "Error: Failed to read the LSTM object from the provided filepath '%s'.\n", filepath);
    return NULL;
  }
  // Unserialize the data.
  struct lstm_cell *cell = lstm_unserialize(data);
  if (cell == NULL) {
    fprintf(stderr, "Error: Failed to unserialize the LSTM cell object using the data from the given filepath '%s'.\n", filepath);
  }
  // Free the memory.
  allocator_free(data);
  // Return the unserialized LSTM cell object.
  return cell;
}

/** {@inheritdoc} */
int lstm_file_save(struct lstm_cell *cell, const char *filepath) {
  if (cell == NULL) {
    fprintf(stderr, "Error: The provided LSTM cell is invalid.\n");
    return 1;
  }
  if (filepath == NULL) {
    fprintf(stderr, "Error: The provided filepath is invalid.\n");
    return 1;
  }
  // Serialize the LSTM object.
  char *data = lstm_serialize(cell);
  if (data == NULL) {
    fprintf(stderr, "Error: Failed to serialize the LSTM cell object.\n");
    return 1;
  }
  // Save the data into the given file.
  int result = file_put_contents(filepath, data);
  // Free the memory.
  allocator_free(data);
  // Returns the result.
  return result == WRITE_SUCCESS ? 0 : 1;
}
