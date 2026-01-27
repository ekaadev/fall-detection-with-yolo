import asyncio
import yaml
import sys
from telegram import Bot

async def get_chat_id():
    # Load config to get token
    try:
        with open("config/config.yaml", "r") as f:
            config = yaml.safe_load(f)
            token = config['telegram']['bot_token']
    except Exception as e:
        print(f"Error loading config: {e}")
        return

    if "YOUR_BOT_TOKEN_HERE" in token:
        print("Error: Bot token not set in config/config.yaml")
        return

    print(f"Using Token: {token[:5]}...{token[-5:]}")
    print("\nAttempting to fetch updates...")
    
    bot = Bot(token=token)
    try:
        updates = await bot.get_updates()
        
        if not updates:
            print("\n❌ No messages found!")
            print("Please send a message (e.g., 'Hello') to your bot on Telegram first.")
            print(f"Bot Username: @{ (await bot.get_me()).username }")
            return

        last_update = updates[-1]
        chat_id = last_update.message.chat_id
        user_name = last_update.message.from_user.first_name
        
        print("\n✅ Message Found!")
        print(f"From User: {user_name}")
        print(f"Chat ID: {chat_id}")
        
        # Ask to update config
        print(f"\nDo you want to update 'config/config.yaml' with Chat ID: {chat_id}?")
        choice = input("Update config? (y/n): ").strip().lower()
        
        if choice == 'y':
            with open("config/config.yaml", "r") as f:
                lines = f.readlines()
            
            with open("config/config.yaml", "w") as f:
                for line in lines:
                    if "chat_id:" in line and "YOUR_CHAT_ID_HERE" in line:
                        f.write(f'  chat_id: "{chat_id}"\n')
                    elif "chat_id:" in line and str(chat_id) not in line: # specific overwrite if needed
                         f.write(f'  chat_id: "{chat_id}"\n')
                    else:
                        f.write(line)
            print("Config updated successfully!")
            
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Make sure python-telegram-bot is installed: pip install python-telegram-bot")

if __name__ == "__main__":
    asyncio.run(get_chat_id())
