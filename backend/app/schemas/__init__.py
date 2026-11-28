from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..models.mlp import MNISTMLP

Pixel = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Label = Annotated[int, Field(ge=0, le=9)]
LearningRate = Annotated[float, Field(ge=0.000001, le=0.1, allow_inf_nan=False)]
Optimizer = Literal["Adam", "SGD"]


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Digit(Request):
    pixels: list[Pixel] = Field(min_length=784, max_length=784)
    label: Label | None = None


class TraceRequest(Digit):
    selection: list[list[int]] | None = Field(default=None, min_length=4, max_length=4)

    @model_validator(mode="after")
    def validate_neuron_indices(self):
        if self.selection is not None:
            for indices, size in zip(self.selection, MNISTMLP.sizes, strict=True):
                if (
                    not 1 <= len(indices) <= 16
                    or len(set(indices)) != len(indices)
                    or any(index < 0 or index >= size for index in indices)
                ):
                    raise ValueError("Each layer needs 1–16 unique, valid neuron indices.")
            if self.selection[-1] != list(range(10)):
                raise ValueError("The output selection must contain all ten digits in order.")
        return self


class LabeledTrace(TraceRequest):
    label: Label


class BackpropStep(LabeledTrace):
    optimizer: Optimizer = "Adam"
    learning_rate: LearningRate = 0.001
    expected_revision: int | None = Field(default=None, ge=0)


class TrainingConfig(Request):
    epochs: int = Field(default=5, ge=1, le=100)
    batch_size: int = Field(default=64, ge=16, le=1024)
    learning_rate: LearningRate = 0.001
    optimizer: Optimizer = "Adam"
