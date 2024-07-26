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
    // The LSTMCellTimestamp object is not initialized.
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
  // Free the LSTMCellTimestamp object itself.
  free(timestamp);
}

/**
 * {@inheritdoc}
 */
int lstm_cell_timestamps_init(struct LSTMCell *cell) {
  if (cell == NULL || cell->units <= 0) {
    return 1;
  }
  // Allocate memory for the expected timestamps.
  size_t timestamps_size = sizeof(struct LSTMCellTimestamp *) * cell->units;
  cell->timestamps = (struct LSTMCellTimestamp **)malloc(timestamps_size);
  if (cell->timestamps == NULL) {
    return 1;
  }
  // Initialize LSTM cell timestamps properties.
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
  if (cell == NULL || cell->timestamps == NULL) {
    // Uninitialized Cell timestamps.
    return;
  }
  lstm_cell_timestamps_rewind(cell);
  struct LSTMCellTimestamp *timestamp = lstm_cell_timestamps_current(cell);
  while (timestamp != NULL) {
    // Destroy current timestamp.
    lstm_cell_timestamp_destroy(timestamp);
    cell->timestamps[cell->offset] = NULL;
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
  if (cell != NULL) {
    cell->offset = 0;
  }
}

/**
 * {@inheritdoc}
 */
void lstm_cell_timestamps_end(struct LSTMCell *cell) {
  // Validate input.
  if (cell == NULL || cell->units <= 0) {
    return;
  }
  cell->offset = cell->units - 1;
}

/**
 * {@inheritdoc}
 */
struct LSTMCellTimestamp *lstm_cell_timestamps_current(struct LSTMCell *cell) {
  // Validate input.
  if (cell == NULL || lstm_cell_timestamps_valid(cell) != 0) {
    return NULL;
  }
  return cell->timestamps[cell->offset];
}

/**
 * {@inheritdoc}
 */
void lstm_cell_timestamps_next(struct LSTMCell *cell) {
  // Validate input.
  if (cell == NULL || cell->offset >= cell->units) {
    return;
  }
  cell->offset += 1;
}

/**
 * {@inheritdoc}
 */
void lstm_cell_timestamps_prev(struct LSTMCell *cell) {
  // Validate input.
  if (cell == NULL) {
    return;
  }
  cell->offset -= 1;
}

/**
 * {@inheritdoc}
 */
int lstm_cell_timestamps_valid(struct LSTMCell *cell) {
  // Validate input.
  if (cell == NULL) {
    return 1;
  }
  return (cell->offset >= 0 && cell->offset < cell->units) ? 0 : 1;
}
