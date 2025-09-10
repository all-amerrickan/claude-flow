import { AnthropicProvider } from '../../../src/providers/anthropic-provider';
import { ClaudeAPIClient } from '../../../src/api/claude-client';
import { LLMRequest } from '../../../src/providers/types';
import { ILogger } from '../../../src/core/logger';
import * as fs from 'node:fs';

// Mock dependencies
jest.mock('../../../src/api/claude-client');
jest.mock('node:fs');

const mockLogger: ILogger = {
  info: jest.fn(),
  warn: jest.fn(),
  error: jest.fn(),
  debug: jest.fn(),
  level: 'info',
};

describe('AnthropicProvider', () => {
  let provider: AnthropicProvider;
  let mockClaudeClient: jest.Mocked<ClaudeAPIClient>;

  beforeEach(() => {
    // Reset mocks before each test
    jest.clearAllMocks();

    // Create a new instance of the provider for each test
    provider = new AnthropicProvider({
      logger: mockLogger,
      config: {
        provider: 'anthropic',
        model: 'claude-3-haiku-20240307',
        apiKey: 'test-api-key',
      },
    });

    // Mock the internal claudeClient instance
    // We have to cast to 'any' to set the private property for testing
    mockClaudeClient = new (ClaudeAPIClient as jest.Mock<ClaudeAPIClient>)() as jest.Mocked<ClaudeAPIClient>;
    (provider as any).claudeClient = mockClaudeClient;
  });

  describe('doStreamComplete', () => {
    it('should correctly use promptTokens from the message_start event', async () => {
      // Arrange
      const request: LLMRequest = {
        messages: [{ role: 'user', content: 'Hello' }],
        model: 'claude-3-haiku-20240307',
      };

      // This is the mock stream the client will return
      async function* mockStream() {
        yield {
          type: 'message_start',
          message: {
            id: 'msg_123',
            type: 'message',
            role: 'assistant',
            model: 'claude-3-haiku-20240307',
            usage: { input_tokens: 15, output_tokens: 0 }, // The accurate prompt token count
          },
        };
        yield {
          type: 'content_block_delta',
          delta: { text: 'World' },
        };
        yield {
          type: 'message_delta',
          usage: { output_tokens: 5 },
        };
        yield {
          type: 'message_stop',
        };
      }

      mockClaudeClient.sendMessage.mockResolvedValue(mockStream());

      // Act
      const stream = provider.streamComplete(request);
      let doneEvent;
      for await (const event of stream) {
        if (event.type === 'done') {
          doneEvent = event;
        }
      }

      // Assert
      expect(doneEvent).toBeDefined();
      expect(doneEvent?.usage?.promptTokens).toBe(15); // Check if it used the value from message_start
      expect(doneEvent?.usage?.completionTokens).toBe(5);
      expect(doneEvent?.usage?.totalTokens).toBe(20);

      // Also check that the inaccurate estimation method was NOT called
      const estimateTokensSpy = jest.spyOn(provider as any, 'estimateTokens');
      expect(estimateTokensSpy).not.toHaveBeenCalled();
    });

    it('should correctly handle image content in requests', async () => {
      // Arrange
      const imagePath = 'uploads/test-image.jpg';
      const request: LLMRequest = {
        messages: [
          {
            role: 'user',
            content: [
              { type: 'text', text: 'What is in this image?' },
              { type: 'image_url', image_url: { url: imagePath } },
            ],
          },
        ],
        model: 'claude-3-haiku-20240307',
      };

      // Mock fs calls
      (fs.existsSync as jest.Mock).mockReturnValue(true);
      (fs.readFileSync as jest.Mock).mockReturnValue(Buffer.from('test-image-data'));

      // Mock the API response
      mockClaudeClient.sendMessage.mockResolvedValue({
        id: 'msg_123',
        type: 'message',
        role: 'assistant',
        content: [{ type: 'text', text: 'This is a test image.' }],
        model: 'claude-3-haiku-20240307',
        usage: { input_tokens: 50, output_tokens: 10 },
      } as any);

      // Act
      await provider.complete(request);

      // Assert
      expect(mockClaudeClient.sendMessage).toHaveBeenCalledTimes(1);
      const sentMessages = (mockClaudeClient.sendMessage.mock.calls[0] as any)[0];

      // Check the structure of the message sent to the Claude API
      expect(sentMessages).toHaveLength(1);
      const messageContent = sentMessages[0].content;
      expect(messageContent).toHaveLength(2);

      // Check the text part
      expect(messageContent[0]).toEqual({ type: 'text', text: 'What is in this image?' });

      // Check the image part
      expect(messageContent[1].type).toBe('image');
      expect(messageContent[1].source.type).toBe('base64');
      expect(messageContent[1].source.media_type).toBe('image/jpeg');
      expect(messageContent[1].source.data).toBe(Buffer.from('test-image-data').toString('base64'));
    });
  });
});
