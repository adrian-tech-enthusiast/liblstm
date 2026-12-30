/*
  +----------------------------------------------------------------------+
  | Copyright 2024-2026 Adrián Morelos                                   |
  +----------------------------------------------------------------------+
  | This source file is subject to the Apache License 2.0 that is        |
  | bundled with this package in the file LICENSE, and is available      |
  | through the World Wide Web at                                        |
  | <https://www.apache.org/licenses/LICENSE-2.0>.                       |
  |                                                                      |
  | SPDX-License-Identifier: Apache-2.0                                  |
  +----------------------------------------------------------------------+
  | Author: Adrián Morelos <https://github.com/adrian-tech-enthusiast>   |
  +----------------------------------------------------------------------+
*/

/**
 * @file lstm_cell_train.c
 * @brief One training step of a cell with one sequence: forward, backward and update. Its result
 *   says how well the cell did, and a program prints it and frees it here.
 */

#include <math.h>
#include <stdio.h>
#include <allocator.h>
#include "lstm_cell.h"
#include "lstm_cell_backward.h"
#include "lstm_cell_forward.h"
#include "lstm_log.h"
#include "lstm_output.h"
#include "lstm_update.h"

/**
 * Compute the share of right answers in the sequence that the cell has run.
 *
 * @param const struct lstm_cell *cell
 *   The cell.
 * @param struct vector *const *outputs
 *   The expected output of each step, NULL where there is none. At least one is there.
 *
 * @return double
 *   The mean over the steps that have an expected output.
 */
static double compute_accuracy(const struct lstm_cell *cell, struct vector *const *outputs) {
  double accuracy_sum = 0.0;
  int answer_count = 0;
  for (int i = 0; i < cell->step_count; i++) {
    if (outputs[i] != NULL) {
      accuracy_sum += lstm_internal_output_accuracy(cell->output_kind, cell->steps[i]->output, outputs[i]->items);
      answer_count++;
    }
  }
  return accuracy_sum / answer_count;
}

/**
 * Measure how well the cell did on the sequence that it has run, and keep the errors for the way
 * back.
 *
 * @param struct lstm_cell *cell
 *   The cell.
 * @param struct vector *const *outputs
 *   The expected output of each step, which is checked.
 *
 * @return struct lstm_cell_training_result
 *   The three numbers. The loss may be infinite.
 */
static struct lstm_cell_training_result measure_sequence(struct lstm_cell *cell, struct vector *const *outputs) {
  double accuracy = compute_accuracy(cell, outputs);
  double loss = lstm_internal_cell_compare_steps(cell, outputs);
  double perplexity = (cell->output_kind == LSTM_OUTPUT_CLASS) ? exp(loss) : (double)NAN;
  struct lstm_cell_training_result result = {.loss = loss, .perplexity = perplexity, .accuracy = accuracy};
  return result;
}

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
  *result = measure_sequence(cell, outputs);
  lstm_internal_cell_compute_gradient(cell);
  const struct lstm_update update = {.cells = &cell, .cell_count = 1, .gradient_limit = 0.0, .loss = result->loss};
  return lstm_internal_update_run(&update, NULL);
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
