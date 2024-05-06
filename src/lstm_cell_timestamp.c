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
  if (timestamp->in_h != NULL) {
    vector_destroy(timestamp->in_h);
    timestamp->in_h = NULL;
  }
  if (timestamp->in_c != NULL) {
    vector_destroy(timestamp->in_c);
    timestamp->in_c = NULL;
  }
  if (timestamp->out_h != NULL) {
    vector_destroy(timestamp->out_h);
    timestamp->out_h = NULL;
  }
  if (timestamp->out_c != NULL) {
    vector_destroy(timestamp->out_c);
    timestamp->out_c = NULL;
  }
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
    return 0;
  }
  // Init LSTM cell timestamps properties.
  for (size_t i = 0; i < cell->units; i++) {
    cell->timestamps[i] = lstm_cell_timestamp_create(i);
    if (cell->timestamps[i] == NULL) {
      lstm_cell_timestamps_destroy(cell);
      return 0;
    }
  }
  // Rewind.
  lstm_cell_timestamps_rewind(cell);
  // Return a success response.
  return 1;
}

/**
 * {@inheritdoc}
 */
void lstm_cell_timestamps_destroy(struct LSTMCell *cell) {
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
struct LSTMCellTimestamp *lstm_cell_timestamps_current(struct LSTMCell *cell) {
  return cell->timestamps[cell->offset];
}

/**
 * {@inheritdoc}
 */
void lstm_cell_timestamps_next(struct LSTMCell *cell) {
  if (cell->offset < cell->units) {
    cell->offset += 1;
  }
}

/**
 * {@inheritdoc}
 */
int lstm_cell_timestamps_valid(struct LSTMCell *cell) {
  return (cell->offset < cell->units) ? 1 : 0;
}

/**
 * {@inheritdoc}
 */
void lstm_cell_timestamp_set_input_states(struct LSTMCellTimestamp *timestamp, struct vector *in_h, struct vector *in_c) {
  timestamp->in_h = in_h;
  timestamp->in_c = in_c;
}

/**
 * {@inheritdoc}
 */
void lstm_cell_timestamp_set_output_states(struct LSTMCellTimestamp *timestamp, struct vector *out_h, struct vector *out_c) {
  timestamp->out_h = out_h;
  timestamp->out_c = out_c;
}
