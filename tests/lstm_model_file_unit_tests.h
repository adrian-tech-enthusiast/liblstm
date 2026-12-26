#ifndef LSTM_MODEL_FILE_UNIT_TESTS_H
#define LSTM_MODEL_FILE_UNIT_TESTS_H

/**
 * Check that a saved model comes back as it was, and that a damaged file is refused.
 *
 * @return int
 *   EXIT_SUCCESS when all checks passed; otherwise EXIT_FAILURE.
 */
int run_lstm_model_file_unit_tests(void);

#endif // LSTM_MODEL_FILE_UNIT_TESTS_H
