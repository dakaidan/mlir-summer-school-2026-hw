//===- ListOps.td - List dialect operations ----------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_LIST_IR_LISTOPS
#define MLIR_DIALECT_LIST_IR_LISTOPS

include "list/IR/ListDialect.td"
include "list/IR/ListTypes.td"
include "mlir/IR/CommonTypeConstraints.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/InferTypeOpInterface.td"

class List_Op<string mnemonic, list<Trait> traits = []>
    : Op<List_Dialect, mnemonic, traits>;

// Denotes that `itemArg` has the element type of the list `listArg`.
class List_ItemTypeMatchesElementType<string listArg, string itemArg>
    : TypesMatchWith<"type of '" # itemArg # "' matches the element type of '"
                     # listArg # "'", listArg, itemArg,
                     "::llvm::cast<::mlir::list::ListType>($_self)"
                     ".getElementType()">;

def List_EmptyOp : List_Op<"empty"> {
  let summary = "list without any element";
  let description = [{
    Creates a list that holds no element.

    Example:

    ```mlir
    %li = list.empty : !list.list<i32>
    ```
  }];

  let results = (outs List_ListType:$result);

  let assemblyFormat = "attr-dict `:` qualified(type($result))";
}

def List_LengthOp : List_Op<"length"> {
  let summary = "number of elements of a list";
  let description = [{
    Returns the number of elements of the operand list.

    Example:

    ```mlir
    %len = list.length %li : !list.list<i32> -> i32
    ```
  }];

  let arguments = (ins List_ListType:$input);
  let results = (outs I32:$result);

  let assemblyFormat =
      "$input attr-dict `:` qualified(type($input)) `->` type($result)";

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input), [{
      build($_builder, $_state, $_builder.getI32Type(), input);
    }]>
  ];
}

def List_PushBackOp : List_Op<"push_back",
    [AllTypesMatch<["input", "result"]>,
     List_ItemTypeMatchesElementType<"input", "item">]> {
  let summary = "list with an element appended";
  let description = [{
    Returns the operand list with `$item` appended to it.

    Example:

    ```mlir
    %longer = list.push_back %li, %item : !list.list<i32>
    ```
  }];

  let arguments = (ins List_ListType:$input, AnyInteger:$item);
  let results = (outs List_ListType:$result);

  let assemblyFormat = "$input `,` $item attr-dict `:` qualified(type($input))";

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input, "::mlir::Value":$item), [{
      build($_builder, $_state, input.getType(), input, item);
    }]>
  ];
}

def List_IsEmptyOp : List_Op<"is_empty"> {
  let summary = "Boolean check if the list is empty";
  let description = [{
    Checks if the list is empty or not


    Example:

    ```mlir
    %ie = list.is_empty %li : i1
    ```
  }];

  let arguments = (ins List_ListType:$input);
  let results = (outs I1:$result);

  let assemblyFormat = "$input attr-dict `:` qualified(type($input))";
}

def List_PrintOp : List_Op<"print"> {
  let summary = "Prints a list";
  let description = [{
    Prints the contents of the list provided as input

    Example:

    ```mlir
    list.print %li : ()
    ```
  }];

  let arguments = (ins List_ListType:$input);
  let results = (outs);

  let assemblyFormat = "$input attr-dict `:` qualified(type($input))";
}

def List_Range : List_Op<"range"> {
  let summary = "Returns a list range";
  let description = [{
    Returns a list of the specified range

    Example:

    ```mlir
    %li = list.range %lb, %ub : !list.list<ANY>
    ```
  }];

  let arguments = (ins I32:$lb, I32:$ub);
  let results = (outs List_ListType:$result);

  let assemblyFormat = [{
    $lb `to` $ub attr-dict `:` qualified(type($result))
  }];
}

def List_Reverse : List_Op<"reverse",
    [AllTypesMatch<["input", "result"]>]
    > {
  let summary = "Reverses a list";
  let description = [{
    Reverses a list

    Example:

    ```mlir
    %rli = list.reverse %li : !list.list<ANY>
    ```
  }];

  let arguments = (ins List_ListType:$input);
  let results = (outs List_ListType:$result);

  let assemblyFormat = "$input attr-dict `:` qualified(type($input))";
}

def List_PeekFrontOp : List_Op<"peek_front",
    [List_ItemTypeMatchesElementType<"input", "result">]
    > {
  let summary = "Returns the first element of a list";
  let description = [{
    Returns the first element of a list

    Example:

    ```mlir
    %first = list.peek_front %li : !list.list<ANY>
    ```
  }];

  let arguments = (ins List_ListType:$input);
  let results = (outs AnyInteger:$result);

  let assemblyFormat = "$input attr-dict `:` qualified(type($input))";
}

def List_PopFrontOp : List_Op<"pop_front",
    [AllTypesMatch<["input", "result"]>]
    > {
  let summary = "Removes the first element of a list";
  let description = [{
    Removes the first element of a list

    Example:

    ```mlir
    %tail = list.pop_front %li : !list.list<ANY>
    ```
  }];

  let arguments = (ins List_ListType:$input);
  let results = (outs List_ListType:$result);

  let assemblyFormat = "$input attr-dict `:` qualified(type($input))";
}


def List_PushFrontOp : List_Op<"push_front",
    [AllTypesMatch<["input", "result"]>,
     List_ItemTypeMatchesElementType<"input", "item">]> {
  let summary = "list with an element prepended";
  let description = [{
    Returns the operand list with `$item` prepended to it.

    Example:

    ```mlir
    %longer = list.push_front %li, %item : !list.list<i32>
    ```
  }];

  let arguments = (ins List_ListType:$input, AnyInteger:$item);
  let results = (outs List_ListType:$result);

  let assemblyFormat = "$input `,` $item attr-dict `:` qualified(type($input))";

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input, "::mlir::Value":$item), [{
      build($_builder, $_state, input.getType(), input, item);
    }]>
  ];
}



#endif // MLIR_DIALECT_LIST_IR_LISTOPS
