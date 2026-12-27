#ifndef LSTM_CELL_H
#define LSTM_CELL_H

#include "../include/lstm.h"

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
 * Tell whether all of some numbers are finite.
 *
 * @param const double *values
 *   The numbers.
 * @param int count
 *   How many there are.
 *
 * @return int
 *   1 when they are; 0 when one is infinite or not a number.
 */
int lstm_internal_are_finite(const double *values, int count);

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

/**
 * Run one step, after the one before it.
 *
 * @param struct lstm_cell *cell
 *   The cell, with room for the step.
 * @param int index
 *   The step, counted from 0. The first one starts from its own in_h and in_c, and each later one from
 *   what the step before it gave.
 * @param const double *input
 *   The step's input: input_size finite numbers.
 *
 * @return int
 *   0 on success; otherwise 1, when the output isn't a finite number.
 */
int lstm_internal_cell_run_step(struct lstm_cell *cell, int index, const double *input);

/**
 * Compare a step's output with the expected one, and keep the error for the backward pass.
 *
 * @param struct lstm_cell *cell
 *   The cell, after the step's forward pass.
 * @param int index
 *   The step, counted from 0.
 * @param const double *expected
 *   The expected output: output_size numbers that lstm_internal_output_is_allowed() accepts. NULL when no answer is
 *   expected.
 *
 * @return double
 *   The step's loss, or 0 when no answer is expected.
 */
double lstm_internal_cell_compare_step(struct lstm_cell *cell, int index, const double *expected);

/**
 * Go back through the last sequence, and add the gradient of its loss to a sum.
 *
 * @param struct lstm_cell *cell
 *   The cell, whose step_count is set, after lstm_internal_cell_compare_step() for each step.
 * @param double scale
 *   What the loss is multiplied with. For the mean over the steps, it is 1 divided by the number of
 *   answers.
 * @param const struct lstm_cell *next
 *   A cell with as many states whose sequence went on from this one's last states, after this function
 *   ran for it. NULL when nothing went on.
 * @param struct lstm_cell_trainable_params *sum
 *   The sum.
 */
void lstm_internal_cell_add_gradients(struct lstm_cell *cell, double scale, const struct lstm_cell *next, struct lstm_cell_trainable_params *sum);

/**
 * Tell whether an update would give finite weights only.
 *
 * @param const struct lstm_cell *cell
 *   The cell.
 * @param const struct lstm_cell_trainable_params *gradients
 *   The gradient, from a cell of the same sizes.
 *
 * @return int
 *   1 when it would; otherwise 0.
 */
int lstm_internal_cell_is_update_finite(const struct lstm_cell *cell, const struct lstm_cell_trainable_params *gradients);

#endif // LSTM_CELL_H
