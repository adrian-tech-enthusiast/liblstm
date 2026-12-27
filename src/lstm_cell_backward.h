/**
 * @file lstm_cell_backward.h
 * @brief The backward pass: a whole sequence for lstm_cell_train(), and its two halves for the models,
 *   which add up the gradients of several sequences.
 */
#ifndef LSTM_CELL_BACKWARD_H
#define LSTM_CELL_BACKWARD_H

#include "../include/lstm.h"

/**
 * Create the workspace of a cell's sizes.
 *
 * @param const struct lstm_cell *cell
 *   The cell, whose sizes are set.
 *
 * @return struct lstm_cell_workspace*
 *   The workspace, which lstm_internal_workspace_destroy() frees; otherwise NULL, when the memory is
 *   missing.
 */
struct lstm_cell_workspace *lstm_internal_workspace_create(const struct lstm_cell *cell);

/**
 * Free a workspace, also when only a part of it was created.
 *
 * @param struct lstm_cell_workspace *workspace
 *   The workspace, or NULL to do nothing.
 */
void lstm_internal_workspace_destroy(struct lstm_cell_workspace *workspace);

/**
 * Check the expected outputs of a sequence, and log the reason when they are refused.
 *
 * @param const struct lstm_cell *cell
 *   The cell.
 * @param struct vector *const *outputs
 *   The expected output of each step, NULL where there is none.
 * @param int step_count
 *   How many steps there are.
 *
 * @return int
 *   0 when the cell can learn from them; otherwise 1.
 */
int lstm_internal_cell_check_outputs(const struct lstm_cell *cell, struct vector *const *outputs, int step_count);

/**
 * Compare the last sequence with its expected outputs, which are checked, and compute the gradient of
 * its loss.
 *
 * @param struct lstm_cell *cell
 *   The cell. Its gradients are written.
 * @param struct vector *const *outputs
 *   The expected output of each step, NULL where there is none.
 *
 * @return struct lstm_cell_training_result
 *   How well the cell did.
 */
struct lstm_cell_training_result lstm_internal_cell_measure(struct lstm_cell *cell, struct vector *const *outputs);

/**
 * Compare a step's output with the expected one, and keep the error for the way back.
 *
 * @param struct lstm_cell *cell
 *   The cell, after the step's forward pass.
 * @param int index
 *   The step, counted from 0.
 * @param const double *expected
 *   The expected output: output_size numbers that lstm_internal_output_is_allowed() allows. NULL when no
 *   answer is expected.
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

#endif // LSTM_CELL_BACKWARD_H
