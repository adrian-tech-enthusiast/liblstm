#include "lstm_cell.h"
#include "lstm_log.h"
#include "lstm_output.h"
#include "lstm_sequence.h"

/** {@inheritdoc} */
const double *lstm_internal_sequence_row(const struct matrix *matrix, int row) {
  return &matrix->items[(size_t)row * (size_t)matrix->columns];
}

/** {@inheritdoc} */
int lstm_internal_sequence_check_input(const struct lstm_cell *cell, const struct matrix *input) {
  if (input == NULL || input->rows < 1 || input->columns != cell->input_size) {
    lstm_internal_log_refusal("A sequence needs a matrix with input_size columns, and a row for each step.");
    return 1;
  }
  for (int row = 0; row < input->rows; row++) {
    const double *numbers = lstm_internal_sequence_row(input, row);
    if (lstm_internal_are_finite(numbers, cell->input_size) == 0) {
      lstm_internal_log_refusal("An input of a sequence isn't a finite number.");
      return 1;
    }
  }
  return 0;
}

/** {@inheritdoc} */
int lstm_internal_sequence_check_expected(const struct lstm_cell *cell, const struct matrix *expected, int most_rows) {
  if (expected == NULL || expected->columns != cell->output_size) {
    lstm_internal_log_refusal("A sequence needs a matrix of expected outputs with output_size columns.");
    return 1;
  }
  if (expected->rows < 1 || expected->rows > most_rows) {
    lstm_internal_log_refusal("A sequence needs from one expected output to as many as it has steps.");
    return 1;
  }
  for (int row = 0; row < expected->rows; row++) {
    const double *answer = lstm_internal_sequence_row(expected, row);
    if (lstm_internal_output_is_allowed(cell->output_kind, answer, cell->output_size) == 0) {
      lstm_internal_log_refusal("An expected output of a sequence isn't finite, or isn't a probability where the model gives one.");
      return 1;
    }
  }
  return 0;
}

/** {@inheritdoc} */
int lstm_internal_sequence_run(struct lstm_cell *cell, const struct matrix *input) {
  for (int step = 0; step < input->rows; step++) {
    const double *numbers = lstm_internal_sequence_row(input, step);
    if (lstm_internal_cell_run_step(cell, step, numbers) != 0) {
      return 1;
    }
  }
  cell->step_count = input->rows;
  return 0;
}
