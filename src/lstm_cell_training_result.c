#include <stdio.h>
#include <allocator.h>
#include "lstm_cell_training_result.h"

/** {@inheritdoc} */
struct lstm_cell_training_result *lstm_internal_training_result_create(void) {
  struct lstm_cell_training_result *result = allocator_allocate(1, sizeof *result);
  if (result == NULL) {
    return NULL;
  }
  result->loss = 0.0;
  result->perplexity = 0.0;
  result->accuracy = 0.0;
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
