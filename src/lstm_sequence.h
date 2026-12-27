#ifndef LSTM_SEQUENCE_H
#define LSTM_SEQUENCE_H

#include "../include/lstm.h"

/**
 * Give one row of a matrix.
 *
 * @param const struct matrix *matrix
 *   The matrix.
 * @param int row
 *   The row, counted from 0.
 *
 * @return const double*
 *   Its first number.
 */
const double *lstm_internal_sequence_row(const struct matrix *matrix, int row);

/**
 * Check the input of a sequence, and log the reason when it is refused.
 *
 * @param const struct lstm_cell *cell
 *   The cell that reads it.
 * @param const struct matrix *input
 *   The input.
 *
 * @return int
 *   0 when the sequence can run; otherwise 1.
 */
int lstm_internal_sequence_check_input(const struct lstm_cell *cell, const struct matrix *input);

/**
 * Check the expected output of a sequence, and log the reason when it is refused.
 *
 * @param const struct lstm_cell *cell
 *   The cell that gives the output.
 * @param const struct matrix *expected
 *   The expected output.
 * @param int most_rows
 *   How many rows it may have.
 *
 * @return int
 *   0 when the cell can learn from it; otherwise 1.
 */
int lstm_internal_sequence_check_expected(const struct lstm_cell *cell, const struct matrix *expected, int most_rows);

/**
 * Run a sequence that is checked through a cell, which has room for it.
 *
 * @param struct lstm_cell *cell
 *   The cell.
 * @param const struct matrix *input
 *   The input.
 *
 * @return int
 *   0 on success; otherwise 1, when an output isn't a finite number.
 */
int lstm_internal_sequence_run(struct lstm_cell *cell, const struct matrix *input);

#endif // LSTM_SEQUENCE_H
