
#ifndef LSTM_CELL_TIMESTAMPS_H
#define LSTM_CELL_TIMESTAMPS_H

#include "../include/lstm.h"

/**
 * Create a new LSTM cell timestamp object.
 *
 * @param int id
 *   The timestamp ID.
 *
 * @return struct LSTMCell*
 *   The pointer to the LSTMCellTimestamp object, otherwise NULL.
 */
struct LSTMCellTimestamp *lstm_cell_timestamp_create(int id);

/**
 * Free the memory associated with an LSTM cell timestamp object.
 *
 * @param struct LSTMCellTimestamp *timestamp
 *   The cell timestamp to be destroy.
 */
void lstm_cell_timestamp_destroy(struct LSTMCellTimestamp *timestamp);

/**
 * Init LSTM cell timestamps.
 *
 * @param struct LSTMCell* cell
 *   The LSTM cell object.
 *
 * @return int
 *   Returns 0 if the init init succeeded, otherwise 1.
 */
int lstm_cell_timestamps_init(struct LSTMCell *cell);

/**
 * Free the memory associated with the timestamps array for the given LSTM cell object.
 *
 * @param struct LSTMCell* cell
 *   The reference to the cell objects whose timestamps need to be destroyed.
 */
void lstm_cell_timestamps_destroy(struct LSTMCell *cell);

/**
 * Rewind the iterator in the given LSTM cell to the first timestamp.
 *
 * @param struct LSTMCell* cell
 *   The LSTM cell object.
 */
void lstm_cell_timestamps_rewind(struct LSTMCell *cell);

/**
 * Set the iterator in the specified LSTM cell to the final/last timestamp.
 *
 * @param struct LSTMCell* cell
 *   The LSTM cell object.
 */
void lstm_cell_timestamps_end(struct LSTMCell *cell);

/**
 * Get the current timestamp in the given LSTM cell object.
 *
 * @param struct LSTMCell* cell
 *   The LSTM cell object.
 *
 * @return struct LSTMCellTimestamp *l
 *   Returns the current timestamp, otherwise NULL.
 */
struct LSTMCellTimestamp *lstm_cell_timestamps_current(struct LSTMCell *cell);

/**
 * Move the iterator in the given LSTM cell forward to next timestamp.
 *
 * @param struct LSTMCell* cell
 *   The LSTM cell object.
 */
void lstm_cell_timestamps_next(struct LSTMCell *cell);

/**
 * Move the iterator in the given LSTM cell backward to the previous timestamp.
 *
 * @param struct LSTMCell* cell
 *   The LSTM cell object.
 */
void lstm_cell_timestamps_prev(struct LSTMCell *cell);

/**
 * Check if the cell contains more timestamps or if the cursor is located on the last timestamp.
 *
 * @param struct LSTMCell* cell
 *   The LSTM cell object.
 *
 * @return int
 *   Returns 0 we have more timestamps available in the cell, otherwise 1.
 */
int lstm_cell_timestamps_valid(struct LSTMCell *cell);

#endif
