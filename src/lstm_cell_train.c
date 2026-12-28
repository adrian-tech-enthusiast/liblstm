/**
 * @file lstm_cell_train.c
 * @brief One training step of a cell with one sequence: forward, backward and update. Its result says
 *   how well the cell did, and a program prints it and frees it here.
 */

#include <math.h>
#include <stdio.h>
#include <allocator.h>
#include "lstm_cell.h"
#include "lstm_cell_backward.h"
#include "lstm_cell_forward.h"
#include "lstm_log.h"

/**
 * Measure the sequence that the cell has run, and take one step against the gradient of its loss.
 *
 * @param struct lstm_cell *cell
 *   The cell.
 * @param struct vector *const *outputs
 *   The expected output of each step, which is checked.
 * @param struct lstm_cell_training_result *result
 *   Where it is written how well the cell did before the update.
 *
 * @return int
 *   0 on success; otherwise 1, and the reason is logged. Every weight is then as it was.
 */
static int learn_sequence(struct lstm_cell *cell, struct vector *const *outputs, struct lstm_cell_training_result *result) {
  *result = lstm_internal_cell_measure(cell, outputs);
  if (!isfinite(result->loss)) {
    return lstm_internal_refuse("The loss isn't a finite number.");
  }
  return lstm_cell_update_trainable_params(cell, cell->gradients);
}

/** {@inheritdoc} */
struct lstm_cell_training_result* lstm_cell_train(struct lstm_cell *cell, struct vector *const *inputs, struct vector *const *outputs, int step_count) {
  if (lstm_internal_cell_is_missing(cell)) {
    lstm_internal_log_refusal("There is no cell to train.");
    return NULL;
  }

  // Whatever happens, the cell holds no sequence after this.
  cell->step_count = 0;
  if (lstm_internal_cell_check_inputs(cell, inputs, step_count) != 0 || lstm_internal_cell_check_outputs(cell, outputs, step_count) != 0) {
    return NULL;
  }

  // The result comes first: when its memory is missing, no weight has changed.
  struct lstm_cell_training_result *result = allocator_allocate_zeroed(1, sizeof(*result));
  if (result == NULL) {
    lstm_internal_log_refusal("There is no memory for a training result.");
    return NULL;
  }

  // The sequence starts without a memory.
  (void)lstm_cell_reset(cell); // It refuses only a missing cell.
  int status = lstm_internal_cell_run(cell, inputs, step_count);
  if (status == 0) {
    status = learn_sequence(cell, outputs, result);
  }
  cell->step_count = 0;
  if (status != 0) {
    lstm_cell_training_result_destroy(result);
    return NULL;
  }
  return result;
}

/** {@inheritdoc} */
void lstm_cell_training_result_destroy(struct lstm_cell_training_result *training_result) {
  allocator_free(training_result);
}

/** {@inheritdoc} */
void lstm_cell_training_result_print(const struct lstm_cell_training_result *training_result) {
  if (training_result == NULL) {
    return;
  }
  printf("Loss       = %.13f\n", training_result->loss);
  printf("Perplexity = %.13f\n", training_result->perplexity);
  printf("Accuracy   = %.13f\n", training_result->accuracy);
}
