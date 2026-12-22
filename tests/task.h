#ifndef TASK_H
#define TASK_H

#include <dataset.h>

/**
 * Reads the content of a file and prints it to the console.
 *
 * This function opens the specified file in read mode, checks for errors,
 * reads the content line by line, and prints it to the console. If any
 * errors occur during opening or reading the file, an error message is
 * displayed, and the function exits with a failure status.
 *
 * @param const char *filename
 *   The name of the file to be read.
 *
 * @return int
 *   Returns EXIT_SUCCESS if the operation is successful, otherwise EXIT_FAILURE.
 */
int task_describe(const char *filename);

/**
 * Generates a dataset of random integer sequences.
 *
 * This function creates a dataset with random sequences of integers,
 * with each sequence being a row in the dataset.
 *
 * @param int count
 *   The number of random sequences to generate in the dataset.
 *
 * @return struct dataset*
 *   Returns a pointer to the one-hot encoded dataset. The caller is responsible for
 *   freeing the memory allocated for this dataset using `dataset_destroy`.
 */
struct dataset *task_dataset(int count);

/**
 * Converts a dataset of integer sequences into a one-hot encoded dataset.
 *
 * This function performs the following steps:
 * 1. Converts the integer dataset into a string dataset based on defined tokens.
 * 2. Encodes the string dataset into integer indices based on the tokens.
 * 3. Converts the integer indices into one-hot encoded vectors.
 * 4. Cleans up all intermediate datasets to prevent memory leaks.
 *
 * @param struct dataset *int_dataset
 *   Pointer to the integer dataset to be converted.
 *
 * @return struct dataset*
 *   Returns a pointer to the one-hot encoded dataset. Returns NULL if any error occurs.
 */
struct dataset *task_dataset_one_hot_encode(struct dataset *int_dataset);

#endif // TASK_H
