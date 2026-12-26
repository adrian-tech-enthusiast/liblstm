#include <stdlib.h>
#include <test.h>
#include "allocation_unit_tests.h"
#include "lstm_cell_unit_tests.h"
#include "lstm_gradient_unit_tests.h"
#include "lstm_learning_unit_tests.h"
#include "lstm_model_file_unit_tests.h"
#include "lstm_model_unit_tests.h"
#include "lstm_output_unit_tests.h"
#include "lstm_pair_file_unit_tests.h"
#include "lstm_pair_unit_tests.h"
#include "test_memory.h"

/**
 * Run every group of tests.
 *
 * @return int
 *   EXIT_SUCCESS when all of them passed; otherwise EXIT_FAILURE.
 */
int main(void) {
  if (test_memory_start() != 0) {
    (void)unit_test_report("the counter", 0, "it stands before malloc()");
    return EXIT_FAILURE;
  }
  const struct unit_test_group groups[] = {
    {"the cell", run_lstm_cell_unit_tests},
    {"the kinds of output", run_lstm_output_unit_tests},
    {"the gradients", run_lstm_gradient_unit_tests},
    {"the model", run_lstm_model_unit_tests},
    {"the file of a model", run_lstm_model_file_unit_tests},
    {"the encoder-decoder", run_lstm_pair_unit_tests},
    {"the file of an encoder-decoder", run_lstm_pair_file_unit_tests},
    {"missing memory", run_allocation_unit_tests},
    {"learning", run_lstm_learning_unit_tests},
  };
  size_t group_count = sizeof(groups) / sizeof(groups[0]);
  struct allocator_counter *counter = test_memory_counter();
  return unit_test_run_groups(groups, group_count, test_memory_blocks, counter);
}
