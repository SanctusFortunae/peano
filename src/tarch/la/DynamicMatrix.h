// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include <string>

#include "ScalarOperations.h"
#include "tarch/Assertions.h"

namespace tarch {
  namespace la {
    class DynamicMatrix;
  } // namespace la
} // namespace tarch

/**
 * My standard matrix is a matrix where the size is fixed at compile time.
 * This is a matrix class where the size is fixed at runtime.
 */
class tarch::la::DynamicMatrix {
private:
  int     _cols;
  int     _rows;
  double* _m;

  static inline int serialise(
    int                  row,
    int                  col,
    [[maybe_unused]] int Rows,
    int                  Cols
  ) {
    return col + row * Cols;
  }

  int inline serialise(int row, int col) const {
    return serialise(row, col, _rows, _cols);
  }

public:
  /**
   * Create empty matrix
   */
  DynamicMatrix(int rows, int cols);

  /**
   * Free the array on the heap. If the matrix has been moved before (due to
   * return value optimisation, e.g.) _m is equal to nullptr and we should
   * not delete it anymore. Otherwise, _m always has to be freed.
   */
  ~DynamicMatrix();

  DynamicMatrix(
    int                                                  rows,
    int                                                  cols,
    std::initializer_list<std::initializer_list<double>> values
  );

  DynamicMatrix(const DynamicMatrix&);
  DynamicMatrix(DynamicMatrix&&);

  /**
   * @param innerProduct If this flag is set, I use the inner product between
   * the two matrices. If it is not set, I use the generalised outer product,
   * i.e. the Kronecker product to construct the new matrix.
   */
  DynamicMatrix(
    const DynamicMatrix& lhs,
    const DynamicMatrix& rhs,
    bool                 innerProduct
  );

  /**
   * Wrap existing data. The matrix takes over the ownership of data and
   * releases it through tarch::freeMemory(). The data hence has to stem from
   * tarch::allocateMemory() with tarch::MemoryLocation::Heap. Data created
   * with new[] or malloc() must not be passed in.
   */
  DynamicMatrix(int rows, int cols, double* data);

  DynamicMatrix& operator=(const DynamicMatrix&) = delete;

  /**
   * This template allows you to write stuff like
   *
   *
   * <pre>

  double P[Rows][Cols] = {
    {3.0/3.0, 0.0,    0.0/3.0, 0.0,     0.0/3.0, 0.0,    0.0/3.0, 0.0},
    {    0.0, 0.0,        0.0, 0.0,         0.0, 0.0,        0.0, 0.0},
    {3.0/3.0, 0.0,    0.0/3.0, 0.0,     0.0/3.0, 0.0,    0.0/3.0, 0.0},
    {    0.0, 0.0,        0.0, 0.0,         0.0, 0.0,        0.0, 0.0},
    ...

  tarch::la::DynamicMatrix myP(Rows,Cols);
  myP = P;

     </pre>
   */
  DynamicMatrix& operator=(
    std::initializer_list<std::initializer_list<double>> values
  );
  /*
      template <int Cols>
      DynamicMatrix& operator=( double values[][Cols] ) {
        assertionEquals(Cols,_cols);
        for (int col=0; col<_cols; col++)
        for (int row=0; row<_rows; row++) {
          _m[ serialise(row,col) ] = values[row][col];
        }
        return *this;
      }
  */

  template <int Cols> bool operator==(double values[][Cols]) const {
    bool result = Cols == _cols;
    for (int col = 0; col < _cols; col++)
      for (int row = 0; row < _rows; row++) {
        result &= tarch::la::equals(_m[serialise(row, col)], values[row][col]);
      }
    return result;
  }

  bool operator==(const DynamicMatrix& matrix) const;

  std::string toString(bool addLineBreaks = false) const;
  /**
   * I often need this in combination with the toString() operation above
   */
  static std::string vectorToString(
    double* values,
    int     entries,
    bool    addLineBreaks = false
  );

  double*       data() { return _m; }
  const double* data() const { return _m; }

  double& operator()(int row, int col);
  double  operator()(int row, int col) const;

  void multiply(double* result, double* x);
  void multiplyBySmallMatrix(double* result, const DynamicMatrix& matrix) const;

  /**
   * This operation assumes that x holds a whole batch of vectors in AoS format.
   * If batchSize is 5, then x points to five vectors of length _rows. The five
   * vectors are store as AoS, i.e. x[0] is the first entry of the first vector,
   * x[1] the first entry of the second vector, and so forth. The multiplication
   * applies the matrix to all vectors stored in x. It assumes that result also
   * holds a sequence of vectors.
   *
   * @param batchSize Number of elements within x/result to which the matrix has
   *                  to be applied in one rush.
   * @param resultSize Number of entries in vector result.  Please note that
   * this number will be multiplied with batchSize, i.e. it is the entries per
   * batch entry.
   * @param firstRow First row to pick from matrix. If the resultSize is equal
   * to the number of rows of the matrix, then this entry should be 0.
   * Otherwise, you can pick only a few rows from the matrix through this
   * offset. The fact that I can use a subset of the matrix requires me to pass
   * in resultSize explicitly.
   */
  void batchedMultiplyAoS(
    double* __restrict__ result,
    const double* __restrict__ x,
    int batchCount,
    int resultSize,
    int firstRow
  );

  /**
   * Wrapper around other batch operation. The whole matrix is used.
   */
  void batchedMultiplyAoS(
    double* __restrict__ result,
    const double* __restrict__ x,
    int batchCount
  );

  /**
   * Split the matrix into blocks of rows of size blockSize. The number of
   * rows now is increased by a factor of numberOfReplications. Each block is
   * replicated numberOfReplications in the final output. For the replicated
   * blocks, we shift each column by shiftAfterEveryReplication. So this
   * entry can be zero if you want no shifts. Due to the shifts, it might
   * happen that we access additional columns. If
   * extendColumnsToAccommodateShifts is set, the operation appends columns
   * as required. If extendColumnsToAccommodateShifts, it simply truncates
   * the shifts.
   */
  void replicateRows(
    int  blockSize,
    int  numberOfReplications,
    int  shiftAfterEveryReplication,
    bool extendColumnsToAccommodateShifts
  );
  void replicateCols(
    int  blockSize,
    int  numberOfReplications,
    int  shiftAfterEveryReplication,
    bool extendColumnsToAccommodateShifts
  );

  /**
   * Insert zero columns
   *
   * @param number How many columns shall be inserted. Has to be at least one.
   * @param where  Number of the first column to be inserted. Put in 0 to insert
   *               one to the left of the matrix.
   * @param repeatEveryKColumns If this one is zero, we insert only once. If it
   *               is bigger then zero, we insert number columns every
   *               repeatEveryKColumns starting from where. So if you pass in
   *               one, then every other column, we'll insert number of columns.
   */
  void insertEmptyColumns(int number, int where, int repeatEveryKColumns = 0);
  void insertEmptyRows(int number, int where, int repeatEveryKColumns = 0);

  /**
   * Shift the rows to the right.
   */
  void shiftRowsDown(int shift, bool wrap = false);
  void shiftColumnsRight(int shift, bool wrap = false);

  void removeColumn(int number);

  /**
   * Scale all entries
   */
  void scale(double value);

  /**
   * Create (square) identify matrix with rows rows and column.
   */
  static tarch::la::DynamicMatrix id(int rows);

  int rows() const;
  int cols() const;
};

/**
 * Wrapper around static routine, so I don't have to use full-qualified name.
 */
tarch::la::DynamicMatrix kroneckerProduct(
  const tarch::la::DynamicMatrix& lhs,
  const tarch::la::DynamicMatrix& rhs
);

tarch::la::DynamicMatrix operator*(
  const tarch::la::DynamicMatrix& A,
  const tarch::la::DynamicMatrix& B
);

// void multiply( double* result, double* x );
