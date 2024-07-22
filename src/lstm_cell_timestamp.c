#include <stdlib.h>
#include "lstm_cell_timestamp.h"

/**
 * {@inheritdoc}
 */
struct LSTMCellTimestamp *lstm_cell_timestamp_create(int id) {
  size_t cell_timestamp_size = sizeof(struct LSTMCellTimestamp);
  struct LSTMCellTimestamp *timestamp = (struct LSTMCellTimestamp *)malloc(cell_timestamp_size);
  if (timestamp == NULL) {
    return NULL;
  }
  // Init LSTM cell timestamp properties.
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
  // Return the LSTM cell timestamp object.
  return timestamp;
}

/**
 * {@inheritdoc}
 */
void lstm_cell_timestamp_destroy(struct LSTMCellTimestamp *timestamp) {
  if (timestamp == NULL) {
    // Uninitialized Cell timestamp object.
    return;
  }
  // Releases memory for the cell and hidden states.
  vector_destroy(timestamp->in_h);
  vector_destroy(timestamp->in_c);
  vector_destroy(timestamp->out_h);
  vector_destroy(timestamp->out_c);
  vector_destroy(timestamp->output);
  vector_destroy(timestamp->cache_f);
  vector_destroy(timestamp->cache_i);
  vector_destroy(timestamp->cache_c);
  vector_destroy(timestamp->cache_o);
  vector_destroy(timestamp->cache_x);
  // Releases the specified block of memory booked for the base cell timestamp.
  free(timestamp);
  timestamp = NULL;
}

/**
 * {@inheritdoc}
 */
int lstm_cell_timestamps_init(struct LSTMCell *cell) {
  // Allocate memory for the expected timestamps.
  size_t timestamps_size = sizeof(struct LSTMCellTimestamp *) * cell->units;
  cell->timestamps = (struct LSTMCellTimestamp **)malloc(timestamps_size);
  if (cell->timestamps == NULL) {
    return 1;
  }
  // Init LSTM cell timestamps properties.
  for (size_t i = 0; i < cell->units; i++) {
    cell->timestamps[i] = lstm_cell_timestamp_create(i);
    if (cell->timestamps[i] == NULL) {
      lstm_cell_timestamps_destroy(cell);
      return 1;
    }
  }
  // Rewind.
  lstm_cell_timestamps_rewind(cell);
  // Return a success response.
  return 0;
}

/**
 * {@inheritdoc}
 */
void lstm_cell_timestamps_destroy(struct LSTMCell *cell) {
  if (cell->timestamps == NULL) {
    // Uninitialized Cell timestamps.
    return;
  }
  lstm_cell_timestamps_rewind(cell);
  struct LSTMCellTimestamp *timestamp = lstm_cell_timestamps_current(cell);
  while (timestamp != NULL) {
    // Destroy current timestamp.
    lstm_cell_timestamp_destroy(timestamp);
    // Move the cursor forward.
    lstm_cell_timestamps_next(cell);
    timestamp = lstm_cell_timestamps_current(cell);
  }
  free(cell->timestamps);
  cell->timestamps = NULL;
}

/**
 * {@inheritdoc}
 */
void lstm_cell_timestamps_rewind(struct LSTMCell *cell) {
  cell->offset = 0;
}

/**
 * {@inheritdoc}
 */
void lstm_cell_timestamps_end(struct LSTMCell *cell) {
  int key_last = cell->units - 1;
  cell->offset = key_last;
}

/**
 * {@inheritdoc}
 */
struct LSTMCellTimestamp *lstm_cell_timestamps_current(struct LSTMCell *cell) {
  if (lstm_cell_timestamps_valid(cell) == 0) {
    return cell->timestamps[cell->offset];
  }
  return NULL;
}

/**
 * {@inheritdoc}
 */
void lstm_cell_timestamps_next(struct LSTMCell *cell) {
  cell->offset += 1;
}

/**
 * {@inheritdoc}
 */
void lstm_cell_timestamps_prev(struct LSTMCell *cell) {
  cell->offset -= 1;
}

/**
 * {@inheritdoc}
 */
int lstm_cell_timestamps_valid(struct LSTMCell *cell) {
  int key_first = 0;
  int key_last = cell->units - 1;
  return (cell->offset >= key_first && cell->offset <= key_last) ? 0 : 1;
}
