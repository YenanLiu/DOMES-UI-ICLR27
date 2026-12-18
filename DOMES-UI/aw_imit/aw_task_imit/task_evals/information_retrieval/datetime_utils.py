# Copyright 2025 The android_world Authors.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Information Retrieval utils for datetime."""

import datetime
import random
from android_world.env import device_constants

DATE_FORMAT = '%B %d %Y'

# Day name mapping
_DAY_NAMES = {
    'Monday': 0,
    'Tuesday': 1,
    'Wednesday': 2,
    'Thursday': 3,
    'Friday': 4,
    'Saturday': 5,
    'Sunday': 6,
}


def get_date(date_str: str) -> datetime.date:
  """Parse a date string, supporting both absolute and relative dates.
  
  Supports:
    - Absolute dates: 'October 15 2023'
    - Relative dates: 'today', 'tomorrow', 'yesterday'
    - Day of week: 'Monday', 'Tuesday', etc. (next occurrence)
    - This day: 'this Sunday', 'this Monday', etc.
    - Next day: 'next Monday', 'next Tuesday', etc.
    - Day after next: 'the Sunday after next', 'the Monday after next', etc.
  
  Args:
    date_str: The date string to parse.
    
  Returns:
    A datetime.date object representing the parsed date.
    
  Raises:
    ValueError: If the date string cannot be parsed.
  """
  # Try absolute date format first
  try:
    return datetime.datetime.strptime(date_str, DATE_FORMAT).date()
  except ValueError:
    pass
  
  # Handle relative dates
  today = device_constants.DT.date()
  
  # Try date format without year (e.g., 'October 04')
  try:
    date_without_year = datetime.datetime.strptime(date_str, '%B %d').date()
    # Use current year if year is missing
    return date_without_year.replace(year=today.year)
  except ValueError:
    pass
  date_str_lower = date_str.lower().strip()
  
  # Handle 'today', 'tomorrow', 'yesterday'
  if date_str_lower == 'today':
    return today
  if date_str_lower == 'tomorrow':
    return today + datetime.timedelta(days=1)
  if date_str_lower == 'yesterday':
    return today - datetime.timedelta(days=1)
  
  # Handle 'this <day>' format (e.g., 'this Sunday')
  if date_str_lower.startswith('this '):
    day_name = date_str[5:].strip()  # Remove 'this '
    if day_name in _DAY_NAMES:
      target_weekday = _DAY_NAMES[day_name]
      current_weekday = today.weekday()
      days_ahead = (target_weekday - current_weekday) % 7
      if days_ahead == 0:
        # If it's the same day, return next week's occurrence
        days_ahead = 7
      return today + datetime.timedelta(days=days_ahead)
  
  # Handle 'next <day>' format (e.g., 'next Monday')
  if date_str_lower.startswith('next '):
    day_name = date_str[5:].strip()  # Remove 'next '
    if day_name in _DAY_NAMES:
      target_weekday = _DAY_NAMES[day_name]
      current_weekday = today.weekday()
      days_ahead = (target_weekday - current_weekday) % 7
      if days_ahead == 0:
        # If it's the same day, return next week's occurrence
        days_ahead = 7
      else:
        # 'next' means at least 7 days ahead
        days_ahead += 7
      return today + datetime.timedelta(days=days_ahead)
  
  # Handle 'the <day> after next' format (e.g., 'the Sunday after next')
  if date_str_lower.startswith('the ') and ' after next' in date_str_lower:
    day_name = date_str[4:date_str_lower.find(' after next')].strip()
    if day_name in _DAY_NAMES:
      target_weekday = _DAY_NAMES[day_name]
      current_weekday = today.weekday()
      days_ahead = (target_weekday - current_weekday) % 7
      if days_ahead == 0:
        # If it's the same day, return 2 weeks ahead
        days_ahead = 14
      else:
        # 'after next' means at least 14 days ahead
        days_ahead += 14
      return today + datetime.timedelta(days=days_ahead)
  
  # Handle bare day name (e.g., 'Monday', 'Sunday')
  if date_str in _DAY_NAMES:
    target_weekday = _DAY_NAMES[date_str]
    current_weekday = today.weekday()
    days_ahead = (target_weekday - current_weekday) % 7
    if days_ahead == 0:
      # If it's the same day, return next week's occurrence
      days_ahead = 7
    return today + datetime.timedelta(days=days_ahead)
  
  # If none of the formats match, raise ValueError
  raise ValueError(f"Date string '{date_str}' does not match any known format.")


def _generate_nl_date_options(date_str: str) -> list[str]:
  """Lists all options for a natural language way of expressing date.

  Possible options include:
    - today, tomorrow, yesterday if they apply
    - <day of week> if the day is within a week in the future or in the past.
    - 'this <day of week>' if the day is within a week in the future.
    - 'the <day of week> after next' if it applies.
    - <month name> <day>
    - <month name> <day> <year>

  Args:
    date_str: The date to rephrase in a natural language formats.

  Returns:
    A list of strings representing the date in a natural way.
  """
  date = get_date(date_str)
  options = [date.strftime('%B %d'), date.strftime(DATE_FORMAT)]
  if date == device_constants.DT.date():
    options.append('today')
  if date == device_constants.DT.date() + datetime.timedelta(days=1):
    options.append('tomorrow')
  if date == device_constants.DT.date() - datetime.timedelta(days=1):
    options.append('yesterday')
  if date > device_constants.DT.date():
    day_name = date.strftime('%A')
    if date - device_constants.DT.date() <= datetime.timedelta(days=7):
      options.append(day_name)
      options.append('this {}'.format(day_name))
    elif date - device_constants.DT.date() <= datetime.timedelta(days=14):
      options.append('the {} after next'.format(day_name))
  if date < device_constants.DT.date():
    day_name = date.strftime('%A')
    if device_constants.DT.date() - date <= datetime.timedelta(days=7):
      options.append(day_name)
  return options


def generate_reworded_date(date_str: str) -> str:
  """Randomly generates a natural language way of expressing date.

  Uses the following options:
    - today, tomorrow, yesterday if they apply
    - <day of week> if the day is within a week in the future or in the past.
    - 'this <day of week>' if the day is within a week in the future.
    - 'the <day of week> after next' if it applies.
    - <month name> <day>
    - <month name> <day> <year>

  Args:
    date_str: The date to rephrase in a natural language format.

  Returns:
    A string representing the date in a natural way.
  """

  options = _generate_nl_date_options(date_str)
  return random.choice(options)


def parse_time(time_str: str) -> datetime.time:
  """Parse a time string into a datetime object using multiple formats.

  The following formats are handled:
    <24 hour format>:<minute> : e.g. 10:00, 15:00
    <12 hour format>:<minute><pm/am>: e.g. 10:00am, 10:00pm
    <12 hour format><pm/am> : e.g. 10am, 10pm

  Args:
    time_str: The string representation of the time.

  Returns:
    A datetime.time object representing the time.

  Raises:
    ValueError: If the time string does not match any of the expected formats.
  """
  time_formats = ('%H:%M', '%I:%M%p', '%I%p')
  for fmt in time_formats:
    try:
      dt = datetime.datetime.strptime(time_str, fmt)
      return datetime.time(hour=dt.hour, minute=dt.minute)
    except ValueError:
      pass
  raise ValueError(f"Time string '{time_str}' does not match any known format.")
