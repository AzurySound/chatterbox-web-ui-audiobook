import asyncio
from telegram_bot.pipeline import generate_highlights

async def main():
    print("Testing generate_highlights...")
    try:
        # We don't actually need to wait for the LLM response if we just want to see the prints,
        # but let's run it with a tiny dummy transcript so we don't get charged much.
        await generate_highlights("This is a test transcript. It doesn't mean much.", language="Russian")
    except Exception as e:
        print(f"Error (expected since proxy might not be running): {e}")

if __name__ == "__main__":
    asyncio.run(main())
