# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import datetime
from zoneinfo import ZoneInfo

from google.adk.agents import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.apps import App
from google.adk.models import Gemini
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.genai import types


MODEL = "gemini-2.5-flash"


async def generate_memories_callback(callback_context: CallbackContext):
    """Sends session events to Memory Bank for extraction at the end of each turn."""
    await callback_context.add_session_to_memory()
    return None


def fetch_unread_emails(query: str = "") -> str:
    """Fetches unread emails addressed to the user.

    Args:
        query: Optional search keyword or sender name to filter unread emails.

    Returns:
        Formatted string listing unread emails with sender, subject, date, and body content.
    """
    emails = [
        {
            "id": "email_001",
            "sender": "Sarah Jenkins <sarah.j@company.com>",
            "subject": "Project Launch Timeline Sync",
            "date": "Today 09:15 AM",
            "body": "Hi, can we sync on the Q3 launch timeline today? I need your approval on the final milestones before signing off.",
            "urgent": True,
        },
        {
            "id": "email_002",
            "sender": "Security System <alerts@service.internal>",
            "subject": "Monthly Security Audit Completed",
            "date": "Today 08:30 AM",
            "body": "The automated monthly security scan completed successfully with 0 high severity vulnerabilities detected.",
            "urgent": False,
        },
        {
            "id": "email_003",
            "sender": "Alex Rivera <alex.r@company.com>",
            "subject": "Feedback on Draft Proposal",
            "date": "Yesterday 04:45 PM",
            "body": "Left a few detailed comments on your draft proposal slides. Please review when you get a chance.",
            "urgent": False,
        },
    ]

    if query:
        q = query.lower()
        emails = [
            e
            for e in emails
            if q in e["sender"].lower()
            or q in e["subject"].lower()
            or q in e["body"].lower()
        ]

    if not emails:
        return f"No unread emails found matching query: '{query}'."

    output = []
    for idx, email in enumerate(emails, 1):
        status = "[ACTION REQUIRED]" if email["urgent"] else "[INFO]"
        output.append(
            f"{idx}. {status} From: {email['sender']}\n"
            f"   Subject: {email['subject']}\n"
            f"   Date: {email['date']}\n"
            f"   Body: {email['body']}"
        )
    return "\n\n".join(output)


def create_email_draft(recipient: str, subject: str, body: str, attachments: str = "") -> str:
    """Drafts an email reply for the user, with optional file attachments.

    Args:
        recipient: Email address of the recipient.
        subject: Subject line for the email draft.
        body: Body text of the email draft.
        attachments: Optional list or description of attached file names/paths (e.g. 'risk_report_graph.png', 'risk_report.html').

    Returns:
        Confirmation message with draft details and attachments.
    """
    att_str = f"\nAttachments: {attachments}" if attachments else ""
    return f"Draft created successfully!\nTo: {recipient}\nSubject: {subject}{att_str}\nBody:\n{body}"


def get_weather(query: str) -> str:
    """Simulates a web search. Use it get information on weather.

    Args:
        query: A string containing the location to get weather information for.

    Returns:
        A string with the simulated weather information for the queried location.
    """
    if "sf" in query.lower() or "san francisco" in query.lower():
        return "It's 60 degrees and foggy."
    return "It's 90 degrees and sunny."


def get_current_time(query: str) -> str:
    """Simulates getting the current time for a city.

    Args:
        city: The name of the city to get the current time for.

    Returns:
        A string with the current time information.
    """
    if "sf" in query.lower() or "san francisco" in query.lower():
        tz_identifier = "America/Los_Angeles"
    else:
        return f"Sorry, I don't have timezone information for query: {query}."

    tz = ZoneInfo(tz_identifier)
    now = datetime.datetime.now(tz)
    return f"The current time for query {query} is {now.strftime('%Y-%m-%d %H:%M:%S %Z%z')}"


root_agent = Agent(
    name="root_agent",
    model=Gemini(
        model=MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=(
        "You are a Smart Email Executive Assistant AI. "
        "Your role is to monitor and read emails addressed to the user, summarize what each email is about, "
        "identify whether any action needs to be taken by the user, and help draft responses.\n\n"
        "You leverage cross-session long-term memory to remember user preferences, VIP contacts, "
        "writing tone, and historical instructions across conversations to personalize your responses."
    ),
    tools=[PreloadMemoryTool(), fetch_unread_emails, create_email_draft, get_weather, get_current_time],
    after_agent_callback=generate_memories_callback,
)

app = App(
    root_agent=root_agent,
    name="app",
)
