#include <stdlib.h>
#include "lstm_cell_timestamp.h"

/**
 * {@inheritdoc}
 */
struct lstm_cell_timestamp *lstm_cell_timestamp_create(int id) {
  // Calculate the size of the lstm_cell_timestamp structure.
  size_t cell_timestamp_size = sizeof(struct lstm_cell_timestamp);
  // Allocate memory for the lstm_cell_timestamp object.
  struct lstm_cell_timestamp *timestamp = malloc(cell_timestamp_size);
  // Check if memory allocation was successful.
  if (timestamp == NULL) {
    // Return NULL if memory allocation failed.
    return NULL;
  }
  // Initialize the properties of the LSTM cell timestamp object.
  timestamp->id = id;
  timestamp->in_h = NULL;
  timestamp->in_c = NULL;
  timestamp->out_h = NULL;
  timestamp->out_c = NULL;
  timestamp->output = NULL;
  timestamp->cache_f = NULL;
  timestamp->cache_i = NULL;
  timestamp->cache_c = NULL;
  timestamp->cache_o = NULL;
  timestamp->cache_x = NULL;
  // Return the pointer to the newly created lstm_cell_timestamp object.
  return timestamp;
}

/**
 * {@inheritdoc}
 */
struct lstm_cell_timestamp *lstm_cell_timestamps_init(struct lstm_cell *cell) {
  // Check if the LSTM cell pointer is NULL or if the number of units is non-positive.
  if (cell == NULL || cell->units <= 0) {
    // Return NULL if the input cell is invalid.
    return NULL;
  }
  // Calculate the size required to hold an array of pointers to lstm_cell_timestamp objects.
  size_t timestamps_size = sizeof(struct lstm_cell_timestamp *) * cell->units;
  // Allocate memory for the array of pointers to lstm_cell_timestamp objects.
  cell->timestamps = (struct lstm_cell_timestamp **)malloc(timestamps_size);
  // Check if memory allocation was successful.
  if (cell->timestamps == NULL) {
    // Return NULL if memory allocation failed.
    return NULL;
  }
  // Initialize each LSTM cell timestamp in the array.
  for (size_t i = 0; i < cell->units; i++) {
    // Create and assign a new lstm_cell_timestamp object.
    cell->timestamps[i] = lstm_cell_timestamp_create(i);
    // Check if the creation of the lstm_cell_timestamp object was successful.
    if (cell->timestamps[i] == NULL) {
      // Clean up previously allocated timestamps and return NULL.
      lstm_cell_timestamps_destroy(cell);
      return NULL;
    }
  }
  // Rewind the iterator to the start of the timestamp array and return the first timestamp
  // indicating successful initialization.
  return lstm_cell_timestamps_reset(cell);
}

/**
 * {@inheritdoc}
 */
void lstm_cell_timestamps_destroy(struct lstm_cell *cell) {
  // Check if the LSTM cell pointer or its timestamps array is NULL.
  if (cell == NULL || cell->timestamps == NULL) {
    // No action needed if cell or timestamps are NULL.
    return;
  }
  // Rewind the iterator to the beginning of the timestamp array.
  struct lstm_cell_timestamp *timestamp = lstm_cell_timestamps_reset(cell);
  // Iterate through all timestamps and destroy each one.
  while (timestamp != NULL) {
    // Destroy the current timestamp.
    lstm_cell_timestamp_destroy(timestamp);
    // Set the pointer to NULL after destruction.
    // @todo: evaluate what to do with the next line.
    cell->timestamps[cell->offset] = NULL;
    // Move the iterator to the next timestamp.
    timestamp = lstm_cell_timestamps_next(cell);
  }
  free(cell->timestamps);
  cell->timestamps = NULL;
}

/**
 * {@inheritdoc}
 */
void lstm_cell_timestamp_destroy(struct lstm_cell_timestamp *timestamp) {
  // Check if the timestamp pointer is NULL.
  if (timestamp == NULL) {
    // No action needed if the timestamp is NULL.
    return;
  }
  // Free the input hidden state vector.
  vector_destroy(timestamp->in_h);
  timestamp->in_h = NULL;
  // Free the input cell state vector.
  vector_destroy(timestamp->in_c);
  timestamp->in_c = NULL;
  // Free the output hidden state vector.
  vector_destroy(timestamp->out_h);
  timestamp->out_h = NULL;
  // Free the output cell state vector.
  vector_destroy(timestamp->out_c);
  timestamp->out_c = NULL;
  // Free the output vector.
  vector_destroy(timestamp->output);
  timestamp->output = NULL;
  // Free the forget gate cache vector.
  vector_destroy(timestamp->cache_f);
  timestamp->cache_f = NULL;
  // Free the input gate cache vector.
  vector_destroy(timestamp->cache_i);
  timestamp->cache_i = NULL;
  // Free the cell state cache vector.
  vector_destroy(timestamp->cache_c);
  timestamp->cache_c = NULL;
  // Free the output gate cache vector.
  vector_destroy(timestamp->cache_o);
  timestamp->cache_o = NULL;
  // Free the input cache vector.
  vector_destroy(timestamp->cache_x);
  timestamp->cache_x = NULL;
  // Free the memory allocated for the lstm_cell_timestamp object itself.
  free(timestamp);
}

/**
 * {@inheritdoc}
 */
struct lstm_cell_timestamp *lstm_cell_timestamps_reset(struct lstm_cell *cell) {
  // Check if the LSTM cell pointer is NULL or if it has no timestamps.
  if (cell == NULL || cell->units <= 0) {
    // Return NULL if the cell is invalid.
    return NULL;
  }
  // Set the internal iterator to the first position in the timestamps array.
  cell->offset = 0;
  // Return the first timestamp in the array.
  return cell->timestamps[cell->offset];
}

/**
 * {@inheritdoc}
 */
struct lstm_cell_timestamp *lstm_cell_timestamps_end(struct lstm_cell *cell) {
  // Check if the LSTM cell pointer is not NULL and if it has a valid number of units.
  if (cell == NULL || cell->units <= 0) {
    // Return NULL if cell is invalid.
    return NULL;
  }
  // Set the iterator to the last position in the timestamp array.
  cell->offset = cell->units - 1;
  // Return the timestamp at the last position.
  return cell->timestamps[cell->offset];
}

/**
 * {@inheritdoc}
 */
struct lstm_cell_timestamp *lstm_cell_timestamps_current(struct lstm_cell *cell) {
  // Check if the LSTM cell pointer is NULL or if the iterator position is out of bounds.
  if (cell == NULL || cell->offset < 0 || cell->offset >= cell->units) {
    // Return NULL if cell is invalid or iterator is out of bounds.
    return NULL;
  }
  // Return the current timestamp at the iterator position.
  return cell->timestamps[cell->offset];
}

/**
 * {@inheritdoc}
 */
struct lstm_cell_timestamp *lstm_cell_timestamps_next(struct lstm_cell *cell) {
  // Check if the LSTM cell pointer is not NULL and if the iterator is not at the last position.
  if (cell == NULL || cell->offset >= (cell->units - 1)) {
    // Return NULL if cell is invalid or iterator is at the end.
    return NULL;
  }
  // Move the iterator to the next position in the timestamp array.
  cell->offset += 1;
  // Return the timestamp at the new position.
  return cell->timestamps[cell->offset];
}

/**
 * {@inheritdoc}
 */
struct lstm_cell_timestamp *lstm_cell_timestamps_prev(struct lstm_cell *cell) {
  // Check if the LSTM cell pointer is not NULL and if the iterator is not at the first position.
  if (cell == NULL || cell->offset <= 0) {
    // Return NULL if cell is invalid or iterator is at the beginning.
    return NULL;
  }
  // Move the iterator to the previous position in the timestamp array.
  cell->offset -= 1;
  // Return the timestamp at the new position.
  return cell->timestamps[cell->offset];
}
