
#ifndef LSTM_CELL_TIMESTAMPS_H
#define LSTM_CELL_TIMESTAMPS_H

#include "../include/lstm.h"

/**
 * Create a new LSTM cell timestamp object.
 *
 * Allocates and initializes a new LSTM cell timestamp object with the given ID.
 *
 * @param int id
 *   The timestamp ID.
 *
 * @return struct LSTMCell*
 *   A pointer to the newly created LSTMCellTimestamp object, or NULL if the allocation fails.
 */
struct LSTMCellTimestamp *lstm_cell_timestamp_create(int id);

/**
 * Initialize the timestamps for an LSTM cell.
 *
 * Allocates memory for and initializes an array of LSTM cell timestamps within the given LSTM cell object.
 * Sets the iterator to the first timestamp in the array.
 *
 * @param struct LSTMCell *cell
 *   A pointer to the LSTM cell object to be initialized.
 *
 * @return struct LSTMCellTimestamp*
 *   A pointer to the first timestamp if initialization is successful, or NULL if an error occurs.
 */
struct LSTMCellTimestamp *lstm_cell_timestamps_init(struct LSTMCell *cell);

/**
 * Free the memory associated with the timestamps array for a given LSTM cell object.
 *
 * Deallocates memory for all LSTM cell timestamps and their associated vectors, then frees the timestamps array.
 *
 * @param struct LSTMCell* cell
 *   A pointer to the LSTM cell object whose timestamps need to be destroyed.
 */
void lstm_cell_timestamps_destroy(struct LSTMCell *cell);

/**
 * Free the memory associated with an LSTM cell timestamp object.
 *
 * Deallocates memory for the LSTM cell timestamp object and its associated vectors.
 *
 * @param struct LSTMCellTimestamp *timestamp
 *   A pointer to the LSTMCellTimestamp object to be destroyed.
 */
void lstm_cell_timestamp_destroy(struct LSTMCellTimestamp *timestamp);

/**
 * Reset the iterator of the LSTM cell to the first timestamp.
 *
 * Moves the internal iterator of the LSTM cell timestamps to the first timestamp in the array,
 * allowing access to the first timestamp in the collection.
 *
 * @param struct LSTMCell* cell
 *   A pointer to the LSTM cell object whose iterator is to be reset.
 */
struct LSTMCellTimestamp *lstm_cell_timestamps_reset(struct LSTMCell *cell);

/**
 * Set the iterator in the LSTM cell to the last timestamp.
 *
 * Moves the internal iterator of the LSTM cell timestamps to the last timestamp in the array. This allows access
 * to the final timestamp in the collection.
 *
 * @param struct LSTMCell* cell
 *   A pointer to the LSTM cell object whose iterator is to be set to the end.
 */
struct LSTMCellTimestamp *lstm_cell_timestamps_end(struct LSTMCell *cell);

/**
 * Get the current timestamp in the given LSTM cell object.
 *
 * Retrieves the timestamp at the current iterator position.
 *
 * @param struct LSTMCell* cell
 *  A pointer to the LSTM cell object.
 *
 * @return struct LSTMCellTimestamp*
 *   The timestamp at the current iterator position, or NULL if the iterator is out of bounds.
 */
struct LSTMCellTimestamp *lstm_cell_timestamps_current(struct LSTMCell *cell);

/**
 * Move the iterator forward to the next timestamp.
 *
 * Advances the iterator to the next timestamp in the array before returning the element value.
 *
 * @param struct LSTMCell* cell
 *   A pointer to the LSTM cell object.
 *
 * @return struct LSTMCellTimestamp*
 *   The next timestamp in the array, or NULL if the iterator is at the end of the array.
 */
struct LSTMCellTimestamp *lstm_cell_timestamps_next(struct LSTMCell *cell);

/**
 * Move the iterator backward to the previous timestamp.
 *
 * Rewinds the iterator to the previous timestamp in the array before returning the element value.
 *
 * @param struct LSTMCell* cell
 *   A pointer to the LSTM cell object.
 *
 * @return struct LSTMCellTimestamp*
 *   The previous timestamp in the array, or NULL if the iterator is at the beginning of the array.
 */
struct LSTMCellTimestamp *lstm_cell_timestamps_prev(struct LSTMCell *cell);

#endif
