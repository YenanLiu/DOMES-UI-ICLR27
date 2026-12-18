# SPDX-License-Identifier: Apache-2.0
# Adapted for DataScope. See NOTICE for attribution.
import dataclasses
from typing import ClassVar, Optional


@dataclasses.dataclass(frozen=True)
class CalendarEvent:
    """Represents a calendar event from the Simple Calendar Pro database."""

    start_ts: int
    end_ts: int
    title: str
    location: str = ""
    description: str = ""
    repeat_interval: int = 0
    repeat_rule: int = 0

    # Currently unused. We fill in with default values.
    reminder_1_minutes: int = -1
    reminder_2_minutes: int = -1
    reminder_3_minutes: int = -1
    reminder_1_type: int = 0
    reminder_2_type: int = 0
    reminder_3_type: int = 0
    repeat_limit: int = 0
    repetition_exceptions: str = "[]"
    attendees: str = ""
    import_id: str = ""
    time_zone: str = "UTC"
    flags: int = 0
    event_type: int = 1
    parent_id: int = 0
    last_updated: int = 0
    source: str = "imported-ics"
    availability: int = 0
    color: int = 0
    type: int = 0

    # Events in the database get an ID, due to autoincrement. Events initialized
    # independent on the DB do not need an ID.
    id: int = -1


@dataclasses.dataclass(frozen=True)
class Recipe:
    """Dataclass for a recipe in the Broccoli app."""

    title: str
    description: str = ""
    servings: str = ""
    preparationTime: str = ""  # pylint: disable=invalid-name
    source: str = ""
    ingredients: str = ""
    directions: str = ""
    favorite: int = 0

    imageName: str = ""  # pylint: disable=invalid-name

    # Auto-incremented primary key, default to -1 when not retrieved from the
    # database
    recipeId: int = -1  # pylint: disable=invalid-name


@dataclasses.dataclass(frozen=True)
class Expense:
    """Dataclass for an expense record."""

    name: str
    amount: int
    category: int = 0
    note: Optional[str] = ""
    created_date: int = 0
    modified_date: int = 0

    # Auto-incremented primary key, default to -1 when not retrieved from the
    # database
    expense_id: int = -1
    category_id_to_name: ClassVar[dict[int, str]] = {
        1: "Others",
        2: "Income",
        3: "Food",
        4: "Housing",
        5: "Social",
        6: "Entertainment",
        7: "Transportation",
        8: "Clothes",
        9: "Health Care",
        10: "Education",
        11: "Donation",
    }

    @property
    def amount_dollars(self) -> str:
        return f"${self.amount / 100:.2f}"

    @property
    def category_name(self) -> str:
        return self.category_id_to_name[self.category]


@dataclasses.dataclass(frozen=True)
class PlaylistInfo:
    """Represents a playlist and metadata in VLC or similar media apps."""

    playlist_name: str
    media_file_name: str
    order_in_playlist: int
    duration_ms: int | None = None


# pylint: disable=invalid-name
@dataclasses.dataclass(frozen=True)
class Task:
    """Dataclass for a task in the application."""

    title: str
    importance: int = 0
    dueDate: int = 0
    hideUntil: int = 0
    created: int = 0
    modified: int = 0
    completed: int = 0
    deleted: int = 0
    notes: str | None = None
    estimatedSeconds: int = 0
    elapsedSeconds: int = 0
    timerStart: int = 0
    notificationFlags: int = 0
    lastNotified: int = 0
    recurrence: str | None = None
    repeat_from: int = 0
    calendarUri: str | None = None
    remoteId: str = ""
    collapsed: int = 0
    parent: int = 0
    order: int | None = None
    read_only: int = 0
    # pylint: enable=invalid-name

    # Auto-incremented primary key, default to -1 when not retrieved from the
    # database
    _id: int = -1
