import base64
import logging

from langgraph.types import Command

from dotenv import load_dotenv
load_dotenv()

from src.agent import gmail_agent


logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO,
    datefmt='%Y-%m-%d %H:%M:%S'
)

logger = logging.getLogger(__name__)



from langgraph.types import Command, Interrupt
import base64

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "email-thread-1"}}

    while True:
        user_input = input("Enter user message: ")

        if user_input in set(["bye", "exit"]):
            logger.info("Bye!!")
            break
        
        interrupt_data = None
        interrupted = False
        
        # Stream until interrupt or completion
        for mode, chunk in gmail_agent.stream(
            {"messages": [{"role": "user", "content": user_input}]},
            config=config,
            stream_mode=["updates", "messages"],
        ):
            if mode == "updates" and "__interrupt__" in chunk:
                print(f"\n⏸️ Waiting for approval:")
                interrupt_data = chunk["__interrupt__"]
                interrupted = True
                break
            elif mode == "messages":
                token, _ = chunk
                if token.content:
                    print(token.content, end="", flush=True)
        
        # If interrupted, ask user for decision
        if interrupted and interrupt_data:
            print("*"*40)
            print(interrupt_data)
            print("*"*40)
            print("\n")
            while True:
                decision = input(
                    "What would you like to do?\n"
                    "1. approve - Send email as-is\n"
                    "2. edit - Modify and send\n"
                    "3. reject - Don't send\n"
                    "Enter (approve/edit/reject): "
                ).strip().lower()

                if decision == "approve":
                    print("\n✅ Sending email...\n")
                    result = gmail_agent.invoke(
                        Command(resume={"decisions": [{"type": "approve"}]}),
                        config=config,
                    )
                    print("Email sent successfully!\n")
                    break

                elif decision == "edit":
                    # Access Interrupt.value to get the actual data
                    interrupt_obj = interrupt_data[0]  # First interrupt
                    interrupt_value = interrupt_obj.value  # Get the dict inside
                    
                    action_req = interrupt_value["action_requests"][0]
                    print("\nCurrent email details:")
                    print(f"Action: {action_req['name']}")
                    print(f"Arguments: {action_req['args']}\n")
                    
                    edited_input = input("Enter edited message content: ").strip()
                    
                    # Extract original recipient and subject
                    raw_message = action_req['args'].get('message', '')
                    recipient = action_req['args'].get('to', 'recipient@example.com')
                    subject = action_req['args'].get('subject', 'No Subject')
                    
                    # Resume with edited action
                    result = gmail_agent.invoke(
                        Command(
                            resume={
                                "decisions": [
                                    {
                                        "type": "edit",
                                        "edited_action": {
                                            "name": "send_gmail_message",
                                            "args": {
                                                "to": recipient,
                                                "subject": subject,
                                                "message": edited_input,
                                            },
                                        },
                                    }
                                ]
                            }
                        ),
                        config=config,
                    )
                    print("\n✅ Email sent with edits!\n")
                    break

                elif decision == "reject":
                    feedback = input("Provide rejection feedback (optional): ").strip()
                    print("\n❌ Email rejected.\n")
                    result = gmail_agent.invoke(
                        Command(
                            resume={
                                "decisions": [
                                    {
                                        "type": "reject",
                                        "message": feedback or "Email rejected by user",
                                    }
                                ]
                            }
                        ),
                        config=config,
                    )
                    break

                else:
                    print("Invalid choice. Please enter 'approve', 'edit', or 'reject'.\n")