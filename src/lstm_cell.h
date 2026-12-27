/**
 * @file lstm_cell.h
 * @brief What the models ask of a cell's life beyond the public header: a cell without weights, and room
 *   for a sequence.
 */
#ifndef LSTM_CELL_H
#define LSTM_CELL_H

#include "../include/lstm.h"

/**
 * Tell whether a setting, such as the learning rate, is a finite number that isn't negative.
 *
 * @param double value
 *   The setting.
 *
 * @return int
 *   1 when it is; otherwise 0, also for NaN.
 */
int lstm_internal_is_finite_non_negative(double value);

/**
 * Create a cell whose weights and biases are zero, for a caller that sets them all.
 *
 * @param int units
 *   For how many steps the cell makes room now.
 * @param int input_size
 *   How many numbers one step reads.
 * @param int output_size
 *   How many numbers one step gives.
 * @param int states_size
 *   How many numbers each of the two states has.
 * @param double learning_rate
 *   The learning rate.
 *
 * @return struct lstm_cell*
 *   The cell, which lstm_cell_destroy() frees; otherwise NULL, as lstm_cell_create().
 */
struct lstm_cell *lstm_internal_cell_create_zeros(int units, int input_size, int output_size, int states_size, double learning_rate);

/**
 * Make room for a sequence: create the steps that are missing.
 *
 * @param struct lstm_cell *cell
 *   The cell.
 * @param int step_count
 *   How many steps the sequence has.
 *
 * @return int
 *   0 on success; otherwise 1, when the memory is missing. The cell keeps the steps that it has.
 */
int lstm_internal_cell_reserve_steps(struct lstm_cell *cell, int step_count);

#endif // LSTM_CELL_H
